import re
import subprocess
import time
import traceback
from datetime import datetime

import jtop
import pandas as pd
import plotly.graph_objects as go
import torch
from trt_inf import TRTInference


class ModelProfiler:
    def __init__(self, models_config):
        self.models_config = models_config
        self.timestamps = []
        self.memory_values = []

    def record_memory_usage(self, jetson):
        mem_info = jetson.memory
        used_mem = mem_info["RAM"]["used"]
        self.timestamps.append(datetime.now())
        self.memory_values.append(used_mem)

    def profile_model_trtexec(self, trt_model_path, shapes):
        model_name = trt_model_path.split("/")[-1].replace(".trt", "")

        self.timestamps.clear()
        self.memory_values.clear()

        jetson = jtop.jtop(interval=0.1)
        jetson.start()
        jetson.memory.clear_cache()
        jetson.memory.clear_cache()
        jetson.attach(self.record_memory_usage)
        jetson.ok(spin=True)

        time.sleep(5)
        output = subprocess.run(
            [
                "trtexec",
                "--useCudaGraph",
                "--useSpinWait",
                f"--loadEngine={trt_model_path}",
                f"--shapes={shapes}",
                "--iterations=20",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        jetson.memory.clear_cache()
        jetson.memory.clear_cache()
        time.sleep(5)

        jetson.detach(self.record_memory_usage)
        jetson.close()

        latency_stats = re.findall(r"(\[I\] Latency:) (.+)", output.stdout)[0][1]
        latency_stats = self.parse_latency_stats(latency_stats)

        memory_stats = self.analyze_memory_usage(model_name)

        return {
            **latency_stats,
            **memory_stats,
        }

    def profile_model_trt_inference(self, trt_model_path, shapes):
        model_name = trt_model_path.split("/")[-1].replace(".trt", "")

        self.timestamps.clear()
        self.memory_values.clear()

        # Parse shapes string (e.g. "input_ids:16x16,pixel_values:1x3x960x960") into tensors
        input_shapes = {}
        for item in shapes.split(","):
            name, shape_str = item.split(":")
            input_shapes[name] = tuple(int(d) for d in shape_str.split("x"))

        jetson = jtop.jtop(interval=0.1)
        jetson.start()
        jetson.memory.clear_cache()
        jetson.memory.clear_cache()
        jetson.attach(self.record_memory_usage)
        jetson.ok(spin=True)

        time.sleep(5)

        trt_model = TRTInference(trt_model_path)
        blob = {name: torch.randn(shape).cuda() for name, shape in input_shapes.items()}

        # Warmup
        for _ in range(5):
            trt_model(blob)
        torch.cuda.synchronize()

        # Measure latency using CUDA events
        latencies = []
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        for _ in range(20):
            start_event.record()
            trt_model(blob)
            end_event.record()
            torch.cuda.synchronize()
            latencies.append(start_event.elapsed_time(end_event))

        del trt_model

        jetson.memory.clear_cache()
        jetson.memory.clear_cache()
        time.sleep(5)

        jetson.detach(self.record_memory_usage)
        jetson.close()

        latency_stats = {
            "min_latency": min(latencies),
            "max_latency": max(latencies),
            "mean_latency": sum(latencies) / len(latencies),
            "median_latency": sorted(latencies)[len(latencies) // 2],
        }

        memory_stats = self.analyze_memory_usage(model_name)

        return {
            **latency_stats,
            **memory_stats,
        }

    def parse_latency_stats(self, latency_str):
        """Parse latency string and extract min, max, mean, median values"""
        min_match = re.search(r"min = ([\d.]+) ms", latency_str)
        max_match = re.search(r"max = ([\d.]+) ms", latency_str)
        mean_match = re.search(r"mean = ([\d.]+) ms", latency_str)
        median_match = re.search(r"median = ([\d.]+) ms", latency_str)

        return {
            "min_latency": float(min_match.group(1)) if min_match else None,
            "max_latency": float(max_match.group(1)) if max_match else None,
            "mean_latency": float(mean_match.group(1)) if mean_match else None,
            "median_latency": float(median_match.group(1)) if median_match else None,
        }

    def analyze_memory_usage(self, model_name):
        base_mem_value = self.memory_values[0]
        start_time = self.timestamps[0]
        normalized_memory_values = [
            ((t - start_time).total_seconds(), (m - base_mem_value) / 1024 / 1024)
            for t, m in zip(self.timestamps, self.memory_values)
        ]

        derivatives = []
        for prev, cur in zip(normalized_memory_values[:-1], normalized_memory_values[1:]):
            x1, y1 = prev
            x2, y2 = cur
            derivative = (y2 - y1) / (x2 - x1)
            derivatives.append(derivative)

        raw_normalized_memory_values = list(zip(*normalized_memory_values))[1]

        start_index, end_index = None, None
        for index, derivative in enumerate(derivatives):
            if not start_index and derivative > 1:  # Threshold for start of significant memory usage
                start_index = index + 1
            if start_index and derivative < -1:  # Threshold for end of significant memory usage
                end_index = index + 1

        peak_memory_usage = max(raw_normalized_memory_values) - min(raw_normalized_memory_values)
        average_memory_usage = sum(raw_normalized_memory_values[start_index:end_index]) / (end_index - start_index)

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=raw_normalized_memory_values, mode="lines", name="RAM Usage"))
        fig.add_vline(x=start_index - 1, line_dash="dash", line_color="green", annotation_text="Start")
        fig.add_vline(x=end_index, line_dash="dash", line_color="red", annotation_text="End")
        fig.update_layout(title=f"RAM Usage During trtexec of {model_name}", yaxis_title="Used RAM (GB)")

        fig.write_html(f"profile_{model_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.html")

        return {
            "peak_memory_usage_gb": peak_memory_usage,
            "average_memory_usage_gb": average_memory_usage,
            "start_index": start_index,
            "end_index": end_index,
            "memory_values": raw_normalized_memory_values,
            "figure": fig,
        }

    def profile_all_models(self):
        results = []
        for i, config in enumerate(self.models_config, 1):
            print(f"[{i}/{len(self.models_config)}] Profiling {config['name']}...")
            try:
                outputs = self.profile_model_trt_inference(config["trt_path"], config["shapes"])
                results.append(
                    {
                        "Model": config["name"],
                        "Input Shape": config["shapes"],
                        "Peak Memory (GB)": round(outputs["peak_memory_usage_gb"], 2),
                        "Avg Memory (GB)": round(outputs["average_memory_usage_gb"], 2),
                        "Min Latency (ms)": outputs["min_latency"],
                        "Max Latency (ms)": outputs["max_latency"],
                        "Mean Latency (ms)": outputs["mean_latency"],
                        "Median Latency (ms)": outputs["median_latency"],
                    }
                )
                print(
                    f"  ✓ Completed - Peak Memory: {outputs['peak_memory_usage_gb']:.2f} GB, Mean Latency: {outputs['mean_latency']:.2f} ms\n"
                )
            except Exception as e:
                print(f"  ✗ Failed: {str(e)}\n")
                traceback.print_exc()
                results.append(
                    {
                        "Model": config["name"],
                        "Input Shape": config["shapes"],
                        "Peak Memory (GB)": None,
                        "Avg Memory (GB)": None,
                        "Min Latency (ms)": None,
                        "Max Latency (ms)": None,
                        "Mean Latency (ms)": None,
                        "Median Latency (ms)": None,
                    }
                )
        return pd.DataFrame(results)


# it's preferrable to manually clear the memory cache before running the script
if __name__ == "__main__":
    models_config = [
        {
            "name": "VideoMAEv2",
            "trt_path": "/workspace/model_repository/videomaev2/1/videomaev2_amp.trt",
            "shapes": "pixel_values:1x3x16x224x224",
        },
        {
            "name": "VideoMAEv2 Base Distill",
            "trt_path": "/workspace/model_repository/videomaev2_distill/1/videomaev2_distill_amp.trt",
            "shapes": "pixel_values:1x3x16x224x224",
        },
        {
            "name": "SigLIP Text Encoder",
            "trt_path": "/workspace/model_repository/siglip_text/1/hf_siglip_text_encoder.trt",
            "shapes": "input_ids:168x64",
        },
        {
            "name": "SigLIP Vision Encoder",
            "trt_path": "/workspace/model_repository/siglip_vision/1/hf_siglip_vision_encoder_fp16.trt",
            "shapes": "pixel_values:1x3x384x384",
        },
        {
            "name": "OwLV2",
            "trt_path": "/workspace/model_repository/owlv2_step=1_detection/1/owlv2_dynamic_prompts_fp16.trt",
            "shapes": "input_ids:16x16,attention_mask:16x16,pixel_values:1x3x960x960",
        },
        {
            "name": "D-FINE",
            "trt_path": "/workspace/model_repository/dfine_step=1_detection/1/dfine-xlarge-obj365.trt",
            "shapes": "pixel_values:1x3x640x640",
        },
    ]

    profiler = ModelProfiler(models_config)
    profiling_df = profiler.profile_all_models()

    print("=" * 150)
    print("AUTOMATED PROFILING RESULTS")
    print("=" * 150)
    print(profiling_df)

    # Save results to CSV
    csv_filename = f"automated_profiling_results_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    profiling_df.to_csv(csv_filename, index=False)
    print(f"\nResults saved to '{csv_filename}'")
