"""
Advanced Usage Examples — Triton Pipeline Builder
==================================================
Programmatic examples showing how to use the pipeline builder as a library.
"""

from pathlib import Path
from pipeline_builder import ModelRepository, ResourceCalculator, Stage


def example_1_simple_pipeline():
    """
    Example 1: Simple Detection + Embedding Pipeline
    
    Use case: Detect objects in images, then generate embeddings for detected regions
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Simple Detection + Embedding Pipeline")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    # Define pipeline stages
    stage1 = Stage(stage_id=1, models=["owl"])  # Detect objects
    stage2 = Stage(stage_id=2, models=["siglip_text", "siglip_vision"])  # Generate embeddings
    
    stages = [stage1, stage2]
    concurrency = 8
    
    # Calculate resources
    gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
    
    print(f"\nPipeline Stages:")
    for stage in stages:
        print(f"  {stage}")
    
    print(f"\nConcurrency: {concurrency} simultaneous requests")
    print(f"\nResource Requirements:")
    print(f"  GPU Memory: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)")
    print(f"  RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)")


def example_2_multi_detector_ensemble():
    """
    Example 2: Multi-Detector Ensemble
    
    Use case: Run multiple detectors in parallel for comparison/voting
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Multi-Detector Ensemble (Parallel Detectors)")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    # Stage 1: Run detectors in parallel
    stage1 = Stage(stage_id=1, models=["owl", "dfine"])
    
    # Stage 2: Generate embeddings from detection results
    stage2 = Stage(stage_id=2, models=["siglip_text", "siglip_vision"])
    
    stages = [stage1, stage2]
    concurrency = 16  # Higher concurrency for batch processing
    
    gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
    
    print(f"\nPipeline Design:")
    print(f"  Stage 1 (Parallel): owl detector + dfine detector")
    print(f"  Stage 2 (Parallel): siglip_text + siglip_vision embeddings")
    print(f"\nBenefit: Detector diversity - combine predictions from multiple models")
    
    print(f"\nConcurrency: {concurrency} simultaneous requests")
    print(f"\nResource Requirements:")
    print(f"  GPU Memory: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)")
    print(f"  RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)")
    
    print(f"\nPer-Stage Breakdown:")
    for stage in stages:
        stage_gpu, stage_ram = calculator.calculate_stage_resources(stage.models, concurrency)
        print(f"\n  {stage}:")
        print(f"    GPU: {stage_gpu:.2f} MB ({stage_gpu/1024:.2f} GB)")
        print(f"    RAM: {stage_ram:.2f} MB ({stage_ram/1024:.2f} GB)")


def example_3_full_pipeline_with_classification():
    """
    Example 3: Full Analysis Pipeline
    
    Use case: Complete analysis including detection, embedding, and classification
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Full Analysis Pipeline (Detection + Embeddings + Classification)")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    # Stage 1: Detection
    stage1 = Stage(stage_id=1, models=["owl", "dfine"])
    
    # Stage 2: Embeddings + Classification
    stage2 = Stage(stage_id=2, models=["siglip_text", "siglip_vision", "videomae"])
    
    stages = [stage1, stage2]
    concurrency = 16
    
    gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
    
    print(f"\nPipeline Structure:")
    print(f"  Input: Raw images")
    print(f"    ↓")
    print(f"  Stage 1: Object Detection (owl + dfine in parallel)")
    print(f"    ↓")
    print(f"  Stage 2: Analysis (embeddings + violence detection in parallel)")
    print(f"    ↓")
    print(f"  Output: Detected objects + embeddings + violence score")
    
    print(f"\nConcurrency: {concurrency} simultaneous requests")
    print(f"\nResource Requirements:")
    print(f"  GPU Memory: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)")
    print(f"  RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)")
    
    # Show model details
    print(f"\nModel Details:")
    all_models = set()
    for stage in stages:
        for model_name in stage.models:
            all_models.update(repo.get_all_dependencies(model_name))
    
    for model_name in sorted(all_models):
        model = repo.get_model(model_name)
        if model:
            print(f"\n  {model.name}:")
            print(f"    Platform: {model.platform}")
            print(f"    Size: {model.engine_size_mb:.2f} MB")


def example_4_scaling_analysis():
    """
    Example 4: Scaling Analysis
    
    Analyze how resource requirements scale with concurrency
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Scaling Analysis (How Concurrency Affects Resources)")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    # Fixed pipeline
    stage1 = Stage(stage_id=1, models=["owl", "dfine"])
    stage2 = Stage(stage_id=2, models=["siglip_text", "siglip_vision"])
    stages = [stage1, stage2]
    
    print(f"\nFixed Pipeline: {[str(s) for s in stages]}")
    print(f"\nScaling with Concurrency:")
    print(f"\n{'Concurrency':<15} {'GPU Memory':<20} {'RAM':<20}")
    print(f"{'-'*15} {'-'*20} {'-'*20}")
    
    for concurrency in [1, 4, 8, 16, 32, 64]:
        gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
        print(f"{concurrency:<15} {gpu_mb/1024:>8.2f} GB{'':<9} {ram_mb/1024:>8.2f} GB")
    
    print(f"\nObservations:")
    print(f"  • GPU memory stays relatively constant (all models loaded)")
    print(f"  • RAM increases linearly with concurrency (more queued requests)")
    print(f"  • High concurrency (>32) requires ≥32 GB RAM")


def example_5_model_information():
    """
    Example 5: Model Information and Dependencies
    
    Explore model metadata and dependencies
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: Model Information and Dependency Analysis")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    
    # Show all ensemble models and their dependencies
    print(f"\nEnsemble Models:")
    for model_name in repo.get_model_names():
        model = repo.get_model(model_name)
        if model and model.platform == "ensemble":
            print(f"\n  {model.name}:")
            print(f"    Dependencies: {model.dependencies}")
            
            # Get all recursive dependencies
            all_deps = repo.get_all_dependencies(model_name)
            print(f"    All components: {sorted(all_deps)}")
            
            # Calculate total size including dependencies
            total_size = sum(
                repo.get_model(dep).engine_size_mb
                for dep in all_deps
                if repo.get_model(dep)
            )
            print(f"    Total GPU memory: {total_size:.2f} MB ({total_size/1024:.2f} GB)")
    
    # Show tensorrt_plan models
    print(f"\n\nTensorRT Models (Standalone Engines):")
    for model_name in repo.get_model_names():
        model = repo.get_model(model_name)
        if model and model.platform == "tensorrt_plan":
            print(f"  {model.name}: {model.engine_size_mb:.2f} MB")


def example_6_custom_scaling():
    """
    Example 6: Find Optimal Concurrency
    
    Determine optimal concurrency for a given GPU/RAM constraint
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: Finding Optimal Concurrency")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    # Fixed pipeline
    stage1 = Stage(stage_id=1, models=["owl", "siglip_text", "siglip_vision"])
    stages = [stage1]
    
    # GPU constraint: 8 GB
    # RAM constraint: 24 GB
    gpu_limit_gb = 8
    ram_limit_gb = 24
    
    print(f"\nConstraints:")
    print(f"  GPU Memory Limit: {gpu_limit_gb} GB")
    print(f"  RAM Limit: {ram_limit_gb} GB")
    
    print(f"\nFinding optimal concurrency...")
    
    optimal_concurrency = None
    for concurrency in range(1, 65):
        gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
        gpu_gb = gpu_mb / 1024
        ram_gb = ram_mb / 1024
        
        if gpu_gb <= gpu_limit_gb and ram_gb <= ram_limit_gb:
            optimal_concurrency = concurrency
        else:
            break
    
    if optimal_concurrency:
        gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, optimal_concurrency)
        print(f"\n✓ Optimal Concurrency: {optimal_concurrency}")
        print(f"  GPU Usage: {gpu_mb/1024:.2f} GB / {gpu_limit_gb} GB")
        print(f"  RAM Usage: {ram_mb/1024:.2f} GB / {ram_limit_gb} GB")
    else:
        print(f"\n✗ Pipeline exceeds constraints at concurrency=1")


def example_7_cost_analysis():
    """
    Example 7: Cost-Benefit Analysis
    
    Compare throughput vs. resource cost for different pipeline configs
    """
    print("\n" + "="*70)
    print("EXAMPLE 7: Cost-Benefit Analysis (Throughput vs. Resources)")
    print("="*70)
    
    repo_path = Path("model_repository")
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    configs = [
        ("Lightweight", ["owl"], 8),
        ("Balanced", ["owl", "siglip_text"], 16),
        ("Heavy", ["owl", "dfine", "siglip_text", "siglip_vision"], 32),
    ]
    
    print(f"\n{'Config':<15} {'Models':<40} {'GPU GB':<10} {'RAM GB':<10} {'Throughput':<12}")
    print(f"{'-'*15} {'-'*40} {'-'*10} {'-'*10} {'-'*12}")
    
    for name, models, concurrency in configs:
        stage = Stage(stage_id=1, models=models)
        gpu_mb, ram_mb = calculator.calculate_pipeline_resources([stage], concurrency)
        throughput = f"{concurrency} req/s"
        
        gpu_gb = gpu_mb / 1024
        ram_gb = ram_mb / 1024
        
        models_str = ", ".join(models)
        print(f"{name:<15} {models_str:<40} {gpu_gb:<10.2f} {ram_gb:<10.2f} {throughput:<12}")
    
    print(f"\nRecommendations:")
    print(f"  • Lightweight: Best for low-latency inference on edge devices")
    print(f"  • Balanced: Recommended for most production deployments")
    print(f"  • Heavy: For maximum throughput, requires high-end GPU (24+ GB VRAM)")


if __name__ == "__main__":
    # Run all examples
    example_1_simple_pipeline()
    example_2_multi_detector_ensemble()
    example_3_full_pipeline_with_classification()
    example_4_scaling_analysis()
    example_5_model_information()
    example_6_custom_scaling()
    example_7_cost_analysis()
    
    print("\n" + "="*70)
    print("All examples completed!")
    print("="*70 + "\n")
