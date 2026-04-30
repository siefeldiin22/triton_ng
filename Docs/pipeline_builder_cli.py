"""
Command-line interface for Pipeline Builder
Alternative to GUI for scripting and testing
"""

from pipeline_builder import (
    ModelRepository,
    ResourceCalculator,
    Stage,
)
from pathlib import Path
import argparse


def list_models(repo: ModelRepository) -> None:
    """List all available models."""
    print("\n" + "=" * 70)
    print("AVAILABLE MODELS".center(70))
    print("=" * 70)
    
    for name in repo.get_model_names():
        model = repo.get_model(name)
        print(f"\n  {name}")
        print(f"    Platform: {model.platform}")
        print(f"    Engine Size: {model.engine_size_mb:.2f} MB ({model.engine_size_mb/1024:.2f} GB)")
        if model.dependencies:
            print(f"    Dependencies: {', '.join(model.dependencies)}")


def build_and_calculate(repo_path: Path) -> None:
    """Interactive pipeline builder."""
    repo = ModelRepository(repo_path)
    calculator = ResourceCalculator(repo)
    
    list_models(repo)
    
    print("\n" + "=" * 70)
    print("BUILD PIPELINE".center(70))
    print("=" * 70)
    
    stages = []
    stage_id = 1
    
    while True:
        print(f"\n[Stage {stage_id}]")
        print("Enter model names (comma-separated) or 'done' to finish:")
        user_input = input("> ").strip()
        
        if user_input.lower() == 'done':
            break
        
        models = [m.strip() for m in user_input.split(',') if m.strip()]
        
        # Validate models
        invalid = [m for m in models if m not in repo.get_model_names()]
        if invalid:
            print(f"Invalid models: {invalid}")
            continue
        
        stage = Stage(stage_id=stage_id, models=models)
        stages.append(stage)
        stage_id += 1
        print(f"Added: {stage}")
    
    if not stages:
        print("No stages added.")
        return
    
    print("\nEnter concurrency level (default: 10):")
    try:
        concurrency = int(input("> ").strip() or "10")
    except ValueError:
        concurrency = 10
    
    # Calculate
    gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
    
    print("\n" + "=" * 70)
    print("RESOURCE CALCULATION RESULTS".center(70))
    print("=" * 70)
    
    print(f"\nPipeline Configuration:")
    print(f"  Stages: {len(stages)}")
    print(f"  Total Models: {sum(len(s.models) for s in stages)}")
    print(f"  Concurrency: {concurrency} requests")
    
    print(f"\nResource Requirements:")
    print(f"  GPU Memory: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)")
    print(f"  RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)")
    
    print(f"\nStage Breakdown:")
    for stage in stages:
        stage_gpu, stage_ram = calculator.calculate_stage_resources(stage.models, concurrency)
        print(f"\n  {stage}:")
        print(f"    GPU: {stage_gpu:.2f} MB ({stage_gpu/1024:.2f} GB)")
        print(f"    RAM: {stage_ram:.2f} MB ({stage_ram/1024:.2f} GB)")
    
    # Model details
    print(f"\nModel Details:")
    all_models = set()
    for stage in stages:
        for model_name in stage.models:
            all_models.update(repo.get_all_dependencies(model_name))
    
    for model_name in sorted(all_models):
        model = repo.get_model(model_name)
        if model:
            deps = repo.get_all_dependencies(model_name)
            print(f"\n  {model.name}:")
            print(f"    Platform: {model.platform}")
            print(f"    Size: {model.engine_size_mb:.2f} MB")
            if len(deps) > 1:
                print(f"    Includes Dependencies: {', '.join(sorted(deps - {model.name}))}")
    
    print("\n" + "=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Triton Pipeline Builder CLI"
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path.cwd() / "model_repository",
        help="Path to model repository (default: ./model_repository)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available models and exit"
    )
    parser.add_argument(
        "--example",
        type=str,
        help="Run a predefined example (e.g., 'owl_siglip')"
    )
    
    args = parser.parse_args()
    
    if not args.repo.exists():
        print(f"Error: Repository not found at {args.repo}")
        return
    
    repo = ModelRepository(args.repo)
    calculator = ResourceCalculator(repo)
    
    if args.list:
        list_models(repo)
        return
    
    if args.example:
        _run_example(repo, calculator, args.example)
        return
    
    build_and_calculate(args.repo)


def _run_example(repo: ModelRepository, calculator: ResourceCalculator, example: str) -> None:
    """Run a predefined example."""
    
    examples = {
        'owl_siglip': {
            'stages': [
                Stage(1, ['owl']),
                Stage(2, ['siglip_text', 'siglip_vision']),
            ],
            'concurrency': 8,
        },
        'dfine_siglip': {
            'stages': [
                Stage(1, ['dfine']),
                Stage(2, ['siglip_text', 'siglip_vision']),
            ],
            'concurrency': 10,
        },
        'full_pipeline': {
            'stages': [
                Stage(1, ['owl', 'dfine']),
                Stage(2, ['siglip_text', 'siglip_vision', 'videomae']),
            ],
            'concurrency': 16,
        },
    }
    
    if example not in examples:
        print(f"Unknown example: {example}")
        print(f"Available: {', '.join(examples.keys())}")
        return
    
    config = examples[example]
    stages = config['stages']
    concurrency = config['concurrency']
    
    print(f"\nRunning Example: {example}")
    print("=" * 70)
    
    gpu_mb, ram_mb = calculator.calculate_pipeline_resources(stages, concurrency)
    
    print(f"Pipeline: {[str(s) for s in stages]}")
    print(f"Concurrency: {concurrency} requests")
    print(f"\nResults:")
    print(f"  GPU Memory: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)")
    print(f"  RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)")


if __name__ == "__main__":
    main()
