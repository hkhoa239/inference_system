#!/usr/bin/env python3
"""
Script to run run_failure.py with different batching algorithms.
Uses a base config file and modifies the batching algorithm for each run.
"""

import os
import sys
import json
import subprocess
import tempfile
import shutil
from pathlib import Path

# Mapping: display name -> config value
# Note: "proposed" in naming corresponds to "kalman" in config
BATCHING_ALGORITHMS = {
    'proposed': 'kalman',  # kalman is stored as "proposed" in file names
    'accscale': 'accscale',
    'infaas': 'infaas',
    'aimd': 'aimd'
}

def load_base_config(config_path):
    """Load the base configuration file."""
    with open(config_path, 'r') as f:
        return json.load(f)

def create_modified_config(base_config, batching_name, batching_value):
    """
    Create a modified config with the specified batching algorithm.
    
    Args:
        base_config: Base configuration dictionary
        batching_name: Display name for the batching algorithm (e.g., 'proposed')
        batching_value: Actual batching algorithm value for config (e.g., 'kalman')
    
    Returns:
        Modified configuration dictionary
    """
    config = base_config.copy()
    
    # Set batching algorithm
    config['batching'] = batching_value
    
    # Enable failures
    config['enable_failures'] = True
    
    # Update log_path to include batching algorithm name
    if 'log_path' in config:
        # Extract base path and modify it
        log_path = config['log_path']
        # Example: "endtoend/clipper_lowacc_failures-zipf_exponential.csv"
        # Change to: "endtoend/clipper_lowacc_{batching_name}_failures-zipf_exponential.csv"
        if '_failures-' in log_path:
            # Insert batching name before _failures
            parts = log_path.split('_failures-')
            config['log_path'] = f"{parts[0]}_{batching_name}_failures-{parts[1]}"
        else:
            # If no _failures pattern, add it
            base_name = log_path.replace('.csv', '')
            config['log_path'] = f"{base_name}_{batching_name}_failures.csv"
    else:
        # Create a default log path
        config['log_path'] = f"endtoend/clipper_lowacc_{batching_name}_failures-zipf_exponential.csv"
    
    return config

def run_failure_simulation(config_path, batching_name, batching_value):
    """
    Run run_failure.py with a modified config file.
    
    Args:
        config_path: Path to the temporary config file
        batching_name: Display name for logging
        batching_value: Batching algorithm value for config
    """
    print(f"\n{'='*80}")
    print(f"Running failure simulation with batching algorithm: {batching_name} ({batching_value})")
    print(f"{'='*80}\n")
    
    # Build command
    cmd = [
        sys.executable,
        'run_failure.py',
        '--config_file', config_path
    ]
    
    try:
        # Run the command
        result = subprocess.run(cmd, check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        print(f"\n✓ Successfully completed run with {batching_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running {batching_name}: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error with {batching_name}: {e}")
        return False

def main():
    """Main function to run all batching algorithm comparisons."""
    # Get base config path
    if len(sys.argv) > 1:
        base_config_path = sys.argv[1]
    else:
        # Default to the config file mentioned
        base_config_path = 'configs/medium-normal_load/clipper_lowacc.json'
    
    # Resolve absolute path
    script_dir = Path(__file__).parent
    base_config_path = script_dir / base_config_path
    
    if not base_config_path.exists():
        print(f"Error: Config file not found: {base_config_path}")
        sys.exit(1)
    
    print(f"Using base config: {base_config_path}")
    print(f"Will run failure simulations with batching algorithms: {list(BATCHING_ALGORITHMS.keys())}\n")
    
    # Load base config
    base_config = load_base_config(base_config_path)
    
    # Create temporary directory for config files
    temp_dir = tempfile.mkdtemp(prefix='failure_batching_')
    print(f"Temporary config files will be stored in: {temp_dir}\n")
    
    results = {}
    
    try:
        # Run for each batching algorithm
        for batching_name, batching_value in BATCHING_ALGORITHMS.items():
            # Create modified config
            modified_config = create_modified_config(base_config, batching_name, batching_value)
            
            # Save to temporary file
            temp_config_path = os.path.join(temp_dir, f'config_{batching_name}.json')
            with open(temp_config_path, 'w') as f:
                json.dump(modified_config, f, indent=4)
            
            print(f"Created config for {batching_name}: {temp_config_path}")
            print(f"  - Batching: {batching_value}")
            print(f"  - Log path: {modified_config.get('log_path', 'N/A')}")
            print(f"  - Failures enabled: {modified_config.get('enable_failures', False)}\n")
            
            # Run the simulation
            success = run_failure_simulation(temp_config_path, batching_name, batching_value)
            results[batching_name] = success
        
        # Print summary
        print(f"\n{'='*80}")
        print("SUMMARY")
        print(f"{'='*80}")
        for batching_name, success in results.items():
            status = "✓ SUCCESS" if success else "✗ FAILED"
            print(f"{batching_name:15s}: {status}")
        print(f"{'='*80}\n")
        
    finally:
        # Clean up temporary directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temporary directory: {temp_dir}")

if __name__ == '__main__':
    main()

