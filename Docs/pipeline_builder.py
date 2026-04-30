"""
Triton Pipeline Builder with Resource Calculator
================================================
A tkinter-based tool to:
  1. Select models from model_repository
  2. Define processing stages with parallel models
  3. Set concurrency level (concurrent requests)
  4. Calculate GPU memory and RAM requirements
  5. Handle ensemble models and their dependencies
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from pathlib import Path
import re
from dataclasses import dataclass, field
from typing import Dict, Set, List, Optional
import os


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class ModelConfig:
    """Represents a single model's configuration."""
    name: str
    path: Path
    platform: str  # 'ensemble', 'tensorrt_plan', 'python', etc.
    max_batch_size: int = 1
    gpu_count: int = 1
    gpu_ids: List[int] = field(default_factory=lambda: [0])
    dependencies: List[str] = field(default_factory=list)
    engine_size_mb: float = 0.0
    
    def __repr__(self) -> str:
        return f"{self.name} ({self.platform})"


@dataclass
class Stage:
    """Represents a processing stage with parallel models."""
    stage_id: int
    models: List[str] = field(default_factory=list)
    
    def __repr__(self) -> str:
        return f"Stage {self.stage_id}: {', '.join(self.models)}"


# ============================================================================
# Config Parser
# ============================================================================

class ConfigParser:
    """Parse Triton config.pbtxt files."""
    
    @staticmethod
    def parse_config(config_path: Path) -> tuple[str, str, List[str], int]:
        """
        Parse a config.pbtxt file.
        Returns: (model_name, platform, dependencies, max_batch_size)
        """
        if not config_path.exists():
            return "", "", [], 1
        
        name = ""
        platform = ""
        dependencies = []
        max_batch_size = 1
        
        with open(config_path, 'r') as f:
            content = f.read()
        
        # Extract model name
        name_match = re.search(r'name:\s*["\']?([^"\'\n]+)', content)
        if name_match:
            name = name_match.group(1).strip()
        
        # Extract platform
        platform_match = re.search(r'platform:\s*["\']?([^"\'\n]+)', content)
        if platform_match:
            platform = platform_match.group(1).strip('"\'')
        
        # Extract max_batch_size
        batch_match = re.search(r'max_batch_size:\s*(\d+)', content)
        if batch_match:
            max_batch_size = int(batch_match.group(1))
        
        # Extract dependencies from ensemble_scheduling
        model_name_matches = re.findall(r'model_name:\s*["\']?([^"\'\n]+)', content)
        if model_name_matches and platform == "ensemble":
            dependencies = [m.strip('"\'') for m in model_name_matches]
        
        return name, platform, dependencies, max_batch_size
    
    @staticmethod
    def get_engine_files(model_path: Path) -> List[Path]:
        """Find engine files (.trt, .engine) in model directory."""
        engines = []
        version_dir = model_path / "1"
        if version_dir.exists():
            for ext in ['.trt', '.engine']:
                engines.extend(version_dir.glob(f'*{ext}'))
        return engines


# ============================================================================
# Model Repository Scanner
# ============================================================================

class ModelRepository:
    """Scan and manage models in the Triton repository."""
    
    def __init__(self, repo_path: Path):
        self.repo_path = Path(repo_path)
        self.models: Dict[str, ModelConfig] = {}
        self.scan()
    
    def scan(self) -> None:
        """Scan the model repository for all models."""
        if not self.repo_path.exists():
            return
        
        for model_dir in self.repo_path.iterdir():
            if not model_dir.is_dir():
                continue
            
            config_path = model_dir / "config.pbtxt"
            if not config_path.exists():
                continue
            
            name, platform, deps, batch_size = ConfigParser.parse_config(config_path)
            
            # Use directory name if config name is empty or just an engine name
            if not name or name.endswith('.trt') or name.endswith('.onnx'):
                name = model_dir.name
            
            # Calculate engine size using directory name (more reliable)
            engine_size = self._calculate_engine_size(model_dir)
            
            model = ModelConfig(
                name=name,
                path=model_dir,
                platform=platform,
                max_batch_size=batch_size,
                dependencies=deps,
                engine_size_mb=engine_size
            )
            
            self.models[model.name] = model
    
    def _calculate_engine_size(self, model_dir: Path) -> float:
        """Calculate total size of engine files in MB."""
        engines = ConfigParser.get_engine_files(model_dir)
        total_size = sum(e.stat().st_size for e in engines if e.exists())
        return total_size / (1024 * 1024)  # Convert to MB
    
    def get_model(self, name: str) -> Optional[ModelConfig]:
        """Get a model by name."""
        return self.models.get(name)
    
    def get_model_names(self) -> List[str]:
        """Get all model names."""
        return sorted(self.models.keys())
    
    def get_all_dependencies(self, model_name: str, visited: Set[str] = None) -> Set[str]:
        """
        Recursively get all dependencies of a model (including itself).
        For ensemble models, includes all sub-models and their dependencies.
        """
        if visited is None:
            visited = set()
        
        if model_name in visited:
            return visited
        
        visited.add(model_name)
        model = self.get_model(model_name)
        
        if model and model.dependencies:
            for dep in model.dependencies:
                # Try to find the dependency, it might be named differently
                if dep in self.models:
                    self.get_all_dependencies(dep, visited)
                else:
                    # Try to find by partial match
                    for model_key in self.models:
                        if dep in model_key or model_key in dep:
                            self.get_all_dependencies(model_key, visited)
                            break
        
        return visited


# ============================================================================
# Resource Calculator
# ============================================================================

class ResourceCalculator:
    """Calculate GPU memory and RAM requirements."""
    
    def __init__(self, repo: ModelRepository):
        self.repo = repo
    
    def calculate_stage_resources(
        self,
        stage_models: List[str],
        concurrency: int
    ) -> tuple[float, float]:
        """
        Calculate GPU memory and RAM for a single stage.
        
        GPU Memory = Sum of all unique model sizes (loaded in parallel)
        RAM = Estimated from batch size, concurrency, and model complexity
        """
        all_models = set()
        
        # Gather all models and their dependencies
        for model_name in stage_models:
            deps = self.repo.get_all_dependencies(model_name)
            all_models.update(deps)
        
        # GPU memory = sum of all model sizes
        gpu_memory_mb = sum(
            self.repo.models[m].engine_size_mb
            for m in all_models
            if m in self.repo.models
        )
        
        # RAM estimation
        ram_mb = self._estimate_ram(all_models, concurrency)
        
        return gpu_memory_mb, ram_mb
    
    def calculate_pipeline_resources(
        self,
        stages: List[Stage],
        concurrency: int
    ) -> tuple[float, float]:
        """
        Calculate total GPU memory and RAM for entire pipeline.
        
        GPU Memory = Maximum GPU memory needed across all stages
        RAM = Sum of RAM for all stages (cumulative for serialized stages)
        """
        max_gpu_mb = 0.0
        total_ram_mb = 0.0
        
        for stage in stages:
            gpu_mb, ram_mb = self.calculate_stage_resources(stage.models, concurrency)
            max_gpu_mb = max(max_gpu_mb, gpu_mb)
            total_ram_mb += ram_mb
        
        # Add buffer for concurrency handling
        concurrency_buffer = max_gpu_mb * (concurrency - 1) * 0.1
        total_ram_mb += concurrency_buffer
        
        return max_gpu_mb, total_ram_mb
    
    def _estimate_ram(self, model_names: Set[str], concurrency: int) -> float:
        """
        Estimate RAM usage based on:
        - Model complexity (number of models)
        - Concurrency level
        - Typical intermediate tensor sizes
        - Model engine sizes
        """
        base_ram = 512  # Base RAM for Triton server
        
        # Add per-model overhead
        per_model_ram = 256  # MB per model
        model_ram = len(model_names) * per_model_ram
        
        # Add concurrency overhead
        concurrency_ram = concurrency * 128  # MB per concurrent request
        
        # Add overhead for intermediate tensors (scale with engine size)
        total_engine_size = sum(
            self.repo.models[m].engine_size_mb
            for m in model_names
            if m in self.repo.models
        )
        tensor_ram = max(100, total_engine_size * 0.2 * concurrency)  # 20% of total engine size per concurrency
        
        return base_ram + model_ram + concurrency_ram + tensor_ram


# ============================================================================
# GUI Application
# ============================================================================

class PipelineBuilderApp:
    """Tkinter application for building pipelines."""
    
    def __init__(self, root: tk.Tk, repo_path: Path):
        self.root = root
        self.root.title("Triton Pipeline Builder")
        self.root.geometry("1200x800")
        
        self.repo = ModelRepository(repo_path)
        self.calculator = ResourceCalculator(self.repo)
        self.stages: List[Stage] = []
        self.next_stage_id = 1
        
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Setup the user interface."""
        # Style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel: Model selection and stage management
        left_panel = ttk.LabelFrame(main_frame, text="Pipeline Configuration")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Available models
        models_label = ttk.Label(left_panel, text="Available Models:")
        models_label.pack(anchor=tk.W, pady=(5, 0))
        
        # Listbox with scrollbar for models
        models_frame = ttk.Frame(left_panel)
        models_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        scrollbar = ttk.Scrollbar(models_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.models_listbox = tk.Listbox(
            models_frame,
            yscrollcommand=scrollbar.set,
            selectmode=tk.MULTIPLE,
            height=10
        )
        self.models_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.models_listbox.yview)
        
        # Populate models
        for model_name in self.repo.get_model_names():
            self.models_listbox.insert(tk.END, model_name)
        
        # Add stage button
        self.add_stage_btn = ttk.Button(
            left_panel,
            text="+ Add Stage",
            command=self._add_stage
        )
        self.add_stage_btn.pack(fill=tk.X, pady=5)
        
        # Stages list
        stages_label = ttk.Label(left_panel, text="Pipeline Stages:")
        stages_label.pack(anchor=tk.W, pady=(10, 0))
        
        # Scrolled frame for stages
        stages_frame_outer = ttk.Frame(left_panel)
        stages_frame_outer.pack(fill=tk.BOTH, expand=True, pady=5)
        
        stages_scrollbar = ttk.Scrollbar(stages_frame_outer)
        stages_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        stages_canvas = tk.Canvas(
            stages_frame_outer,
            yscrollcommand=stages_scrollbar.set,
            bg='white',
            highlightthickness=0
        )
        stages_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stages_scrollbar.config(command=stages_canvas.yview)
        
        self.stages_container = ttk.Frame(stages_canvas)
        self.stages_canvas_window = stages_canvas.create_window(
            (0, 0),
            window=self.stages_container,
            anchor=tk.NW
        )
        
        stages_canvas.bind('<Configure>', self._on_canvas_configure)
        self.stages_container.bind(
            '<Configure>',
            lambda e: stages_canvas.configure(scrollregion=stages_canvas.bbox('all'))
        )
        
        self.stages_listbox = stages_canvas
        
        # Right panel: Concurrency and results
        right_panel = ttk.LabelFrame(main_frame, text="Resource Calculation")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Concurrency input
        concurrency_frame = ttk.Frame(right_panel)
        concurrency_frame.pack(fill=tk.X, pady=10, padx=10)
        
        ttk.Label(concurrency_frame, text="Concurrency (requests):").pack(side=tk.LEFT)
        self.concurrency_var = tk.StringVar(value="10")
        concurrency_spinbox = ttk.Spinbox(
            concurrency_frame,
            from_=1,
            to=1000,
            textvariable=self.concurrency_var,
            width=10
        )
        concurrency_spinbox.pack(side=tk.LEFT, padx=5)
        
        # Calculate button
        calculate_btn = ttk.Button(
            right_panel,
            text="Calculate Resources",
            command=self._calculate_resources
        )
        calculate_btn.pack(fill=tk.X, pady=5, padx=10)
        
        # Results display
        results_label = ttk.Label(right_panel, text="Resource Requirements:")
        results_label.pack(anchor=tk.W, pady=(10, 5), padx=10)
        
        self.results_text = scrolledtext.ScrolledText(
            right_panel,
            height=20,
            width=50,
            state=tk.DISABLED
        )
        self.results_text.pack(fill=tk.BOTH, expand=True, pady=5, padx=10)
        
        # Configure tags for results
        self.results_text.tag_configure('title', font=('Arial', 12, 'bold'))
        self.results_text.tag_configure('header', font=('Arial', 10, 'bold'), foreground='#0066cc')
        self.results_text.tag_configure('value', font=('Courier', 10))
        self.results_text.tag_configure('warning', foreground='#ff6600')
    
    def _on_canvas_configure(self, event):
        """Update scroll region and canvas width."""
        canvas = event.widget
        canvas.itemconfig(self.stages_canvas_window, width=event.width)
    
    def _add_stage(self) -> None:
        """Add a new stage with selected models."""
        selection_indices = self.models_listbox.curselection()
        if not selection_indices:
            messagebox.showwarning("No Selection", "Please select at least one model.")
            return
        
        selected_models = [self.models_listbox.get(i) for i in selection_indices]
        
        # Create new stage
        stage = Stage(stage_id=self.next_stage_id, models=selected_models)
        self.stages.append(stage)
        self.next_stage_id += 1
        
        # Add to UI
        self._render_stage(stage)
        
        # Clear selection
        self.models_listbox.selection_clear(0, tk.END)
    
    def _render_stage(self, stage: Stage) -> None:
        """Render a stage in the stages container."""
        stage_frame = ttk.LabelFrame(
            self.stages_container,
            text=f"Stage {stage.stage_id}"
        )
        stage_frame.pack(fill=tk.X, pady=5)
        
        # Models in stage
        models_text = ", ".join(stage.models)
        models_label = ttk.Label(stage_frame, text=f"Models: {models_text}", wraplength=300)
        models_label.pack(anchor=tk.W, padx=10, pady=5)
        
        # Remove button
        remove_btn = ttk.Button(
            stage_frame,
            text="Remove Stage",
            command=lambda s=stage: self._remove_stage(s)
        )
        remove_btn.pack(fill=tk.X, padx=10, pady=5)
    
    def _remove_stage(self, stage: Stage) -> None:
        """Remove a stage from the pipeline."""
        self.stages.remove(stage)
        self._refresh_stages_display()
    
    def _refresh_stages_display(self) -> None:
        """Refresh the stages display."""
        for widget in self.stages_container.winfo_children():
            widget.destroy()
        
        for stage in self.stages:
            self._render_stage(stage)
    
    def _calculate_resources(self) -> None:
        """Calculate and display resource requirements."""
        try:
            concurrency = int(self.concurrency_var.get())
            if concurrency < 1:
                raise ValueError("Concurrency must be at least 1")
        except ValueError as e:
            messagebox.showerror("Invalid Input", f"Invalid concurrency: {e}")
            return
        
        if not self.stages:
            messagebox.showwarning("No Stages", "Please add at least one stage.")
            return
        
        # Calculate resources
        gpu_mb, ram_mb = self.calculator.calculate_pipeline_resources(
            self.stages,
            concurrency
        )
        
        # Display results
        self._display_results(gpu_mb, ram_mb, concurrency)
    
    def _display_results(self, gpu_mb: float, ram_mb: float, concurrency: int) -> None:
        """Display calculation results."""
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        
        # Format results
        results = []
        results.append(("Resource Calculation Results\n", 'title'))
        results.append(("=" * 40 + "\n\n", 'value'))
        
        results.append(("Pipeline Configuration:\n", 'header'))
        results.append((f"  Stages: {len(self.stages)}\n", 'value'))
        results.append((f"  Total Models: {sum(len(s.models) for s in self.stages)}\n", 'value'))
        results.append((f"  Concurrency: {concurrency} requests\n\n", 'value'))
        
        results.append(("Resource Requirements:\n", 'header'))
        results.append((f"  GPU Memory: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)\n", 'value'))
        results.append((f"  RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)\n\n", 'value'))
        
        results.append(("Stage Breakdown:\n", 'header'))
        for i, stage in enumerate(self.stages, 1):
            stage_gpu, stage_ram = self.calculator.calculate_stage_resources(
                stage.models,
                concurrency
            )
            results.append((f"\n  Stage {i}:\n", 'value'))
            results.append((f"    Models: {', '.join(stage.models)}\n", 'value'))
            results.append((f"    GPU: {stage_gpu:.2f} MB ({stage_gpu/1024:.2f} GB)\n", 'value'))
            results.append((f"    RAM: {stage_ram:.2f} MB ({stage_ram/1024:.2f} GB)\n", 'value'))
        
        # Model details
        results.append(("\n\nModel Details:\n", 'header'))
        all_models = set()
        for stage in self.stages:
            for model_name in stage.models:
                all_models.update(self.repo.get_all_dependencies(model_name))
        
        for model_name in sorted(all_models):
            model = self.repo.get_model(model_name)
            if model:
                results.append((f"\n  {model.name}:\n", 'value'))
                results.append((f"    Platform: {model.platform}\n", 'value'))
                results.append((f"    Size: {model.engine_size_mb:.2f} MB\n", 'value'))
        
        # Insert all results
        for text, tag in results:
            self.results_text.insert(tk.END, text, tag)
        
        self.results_text.config(state=tk.DISABLED)


# ============================================================================
# Main
# ============================================================================

def main():
    # Find the model repository
    script_dir = Path(__file__).parent
    repo_paths = [
        script_dir / "model_repository",
        Path.cwd() / "model_repository",
        Path.home() / "deployed_inference_triton" / "model_repository",
    ]
    
    repo_path = None
    for path in repo_paths:
        if path.exists():
            repo_path = path
            break
    
    if not repo_path:
        print("Error: Could not find model_repository")
        print(f"Searched in: {repo_paths}")
        return
    
    print(f"Using model repository: {repo_path}")
    
    # Create and run app
    root = tk.Tk()
    app = PipelineBuilderApp(root, repo_path)
    root.mainloop()


if __name__ == "__main__":
    main()
