"""Dry-run the release training recipes with the installed Prime-RL launcher."""
import subprocess
import sys
import tomllib
from pathlib import Path

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.trainer import TrainerConfig


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def main():
    root = Path(__file__).resolve().parents[1]
    recipes = root / "configs"
    output = Path(sys.argv[1]).resolve()
    failures = []
    for recipe in sorted(recipes.glob("*.toml")):
        name = recipe.relative_to(recipes).with_suffix("")
        out = output / name
        multi = read_toml(recipe)["deployment"]["type"] == "multi_node"
        args = [root / "run_training.sh", recipe, out, "--dry-run"]
        if multi:
            args += ["--slurm.partition", "compile-test"]
        try:
            subprocess.run(args, check=True)
            for component, schema in [("trainer", TrainerConfig), ("orchestrator", OrchestratorConfig),
                                      ("inference", InferenceConfig)]:
                schema.model_validate(read_toml(out / "configs" / f"{component}.toml"))
            if multi:
                subprocess.run(["bash", "-n", out / "rl.sbatch"], check=True)
        except Exception as error:
            failures.append(name)
            print(f"FAIL {name}: {error}", flush=True)
        else:
            print(f"PASS {name}", flush=True)
    if failures:
        sys.exit(f"Failed recipes: {', '.join(map(str, failures))}")


if __name__ == "__main__":
    main()
