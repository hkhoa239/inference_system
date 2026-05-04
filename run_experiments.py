import argparse
import json
import os
import subprocess

DEFAULT_SCENARIOS = [
    "medium-normal_load"] 
                    #  "zipf_exponential_bursty"]
DEFAULT_CONFIG_FILES = ["infaas.json"]
# , "ours.json"]
# DEFAULT_VARIANTS = ["weighted_low", "uniform", "weighted_high"]
DEFAULT_VARIANTS = ["with_accuracy"]
DEFAULT_RUN_SCRIPT = "run_failure.py"
DEFAULT_OUTPUT_DIR = "endtoend/news/failure"
BURSTY_OUTPUT_DIR = "bursty/news"


def parse_args():
    parser = argparse.ArgumentParser(description="Run end-to-end experiments across scenarios/variants.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=DEFAULT_SCENARIOS,
        help="Scenario names under configs/ and traces/twitter/asplos/",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=DEFAULT_VARIANTS,
        help="Traffic variants (e.g., weighted_low uniform weighted_high)",
    )
    parser.add_argument(
        "--config-files",
        nargs="+",
        default=DEFAULT_CONFIG_FILES,
        help="Config files to run per scenario",
    )
    parser.add_argument(
        "--run-script",
        default=DEFAULT_RUN_SCRIPT,
        help="Entry script used to execute one experiment",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV outputs",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for scenario in args.scenarios:
        config_dir = os.path.join("configs", scenario)
        if not os.path.isdir(config_dir):
            print(f"Skipping scenario '{scenario}': config directory not found at {config_dir}")
            continue

        for config_file in args.config_files:
            config_path = os.path.join(config_dir, config_file)
            if not os.path.isfile(config_path):
                print(f"Skipping config '{config_file}' in scenario '{scenario}': file not found")
                continue

            config_name = os.path.splitext(os.path.basename(config_file))[0]
            with open(config_path, "r") as f:
                base_config = json.load(f)

            batching_algs = ["aimd", "accscale", "kalman"] if config_name == "ours" else [None]

            for alg in batching_algs:
                for variant in args.variants:
                    alg_display = ("ours" if alg == "kalman" else alg) if alg else config_name

                    print(f"\n{'=' * 72}")
                    if alg:
                        print(
                            f" Running scenario={scenario}, config={config_name}, "
                            f"batching={alg}, variant={variant}"
                        )
                    else:
                        print(f" Running scenario={scenario}, config={config_name}, variant={variant}")
                    print(f"{'=' * 72}")

                    new_config = base_config.copy()
                    new_config["trace_path"] = f"traces/twitter/asplos/{scenario}/300_{variant}"
                    if alg:
                        new_config["batching"] = alg

                    new_config["log_path"] = f"{args.output_dir}/{alg_display}_{variant}_{scenario}.csv"

                    if alg:
                        temp_name = f"temp_{scenario}_{config_name}_{alg}_{variant}.json"
                    else:
                        temp_name = f"temp_{scenario}_{config_name}_{variant}.json"
                    temp_config_path = os.path.join(config_dir, temp_name)

                    with open(temp_config_path, "w") as f:
                        json.dump(new_config, f, indent=4)

                    cmd = ["python", args.run_script, "--config_file", temp_config_path]
                    print(f"Executing: {' '.join(cmd)}")

                    try:
                        subprocess.run(cmd, check=True)
                    except subprocess.CalledProcessError as e:
                        alg_text = f" with batching {alg}" if alg else ""
                        print(
                            f"Error running scenario={scenario}, config={config_name}{alg_text}, "
                            f"variant={variant}: {e}"
                        )
                    finally:
                        if os.path.exists(temp_config_path):
                            os.remove(temp_config_path)


if __name__ == "__main__":
    main()
