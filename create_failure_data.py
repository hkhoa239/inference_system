#!/usr/bin/env python3
"""
Script to generate predictor failure schedule data.
This script initializes a simulator and generates failure/recovery events
for predictors with different failure rates per accelerator type.

Failure Rate Multipliers (applied to base failure_rate):
- CPU: 1.5x
- GPU_PASCAL: 1.5x  
- VPU: 1.0x
- GPU_AMPERE: 0.5x

Usage Examples:
    # Using defaults
    python create_failure_data.py
    
    # Using a config file (like run_failure.py)
    python create_failure_data.py --config_file configs/zipf_exponential/infaas.json
    
    # Customizing parameters via command line
    python create_failure_data.py --trace_path traces/model_variants \
        --failure_rate 0.0001 --mean_recovery_time 3000 \
        --predictors_max 20,20,20,20
    
    # Specify custom output file
    python create_failure_data.py --output_file my_failures.csv
"""

import argparse
import logging
import os
import sys
import json
from core.simulator import Simulator


def getargs():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate predictor failure schedule with different rates per accelerator type.'
    )
    parser.add_argument('--config_file', required=False,
                       help='Configuration file (optional, will use defaults if not provided)')
    parser.add_argument('--trace_path', required=False, default='traces/model_variants',
                       help='Path to trace files (default: traces/model_variants)')
    parser.add_argument('--allowed_variants_path', required=False, default='allowed_variants',
                       help='Path to allowed variants (default: allowed_variants)')
    parser.add_argument('--profiling_data', required=False, 
                       default='profiled_data/onnx_profiling_data.csv',
                       help='Path to profiling data CSV')
    parser.add_argument('--predictors_max', required=False, default='10,10,10,10',
                       help='Max predictors per type: CPU,GPU_AMPERE,VPU,GPU_PASCAL (default: 10,10,10,10)')
    parser.add_argument('--failure_rate', required=False, default=0.00003, type=float,
                       help='Base failure rate (default: 0.00003)')
    parser.add_argument('--mean_recovery_time', required=False, default=5000, type=int,
                       help='Mean recovery time in ms (default: 5000)')
    parser.add_argument('--recovery_distribution', required=False, default='exponential',
                       choices=['exponential', 'uniform', 'constant'],
                       help='Recovery time distribution (default: exponential)')
    parser.add_argument('--fixed_seed', required=False, default=42, type=int,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--output_file', required=False, 
                       default='traces/predictor_failure_schedule.csv',
                       help='Output CSV file path (default: traces/predictor_failure_schedule.csv)')
    
    return parser.parse_args()


def create_failure_schedule(
    trace_path,
    allowed_variants_path,
    profiling_data,
    predictors_max,
    failure_rate,
    mean_recovery_time,
    recovery_time_distribution,
    fixed_seed,
    output_file='traces/predictor_failure_schedule.csv'
):
    """
    Create predictor failure schedule by initializing a simulator.
    
    Args:
        trace_path: Path to trace files
        allowed_variants_path: Path to allowed variants files
        profiling_data: Path to profiling data CSV
        predictors_max: Maximum predictors per type [CPU, GPU_AMPERE, VPU, GPU_PASCAL]
        failure_rate: Base failure rate (will be multiplied by type-specific factors)
        mean_recovery_time: Mean time to recover from failure (ms)
        recovery_time_distribution: Distribution for recovery time ('exponential', 'uniform', or 'constant')
        fixed_seed: Random seed for reproducibility
    """
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("Creating Predictor Failure Schedule")
    logger.info("=" * 80)
    logger.info(f"Trace path: {trace_path}")
    logger.info(f"Allowed variants path: {allowed_variants_path}")
    logger.info(f"Profiling data: {profiling_data}")
    logger.info(f"Predictors max: {predictors_max}")
    logger.info(f"Base failure rate: {failure_rate}")
    logger.info(f"Mean recovery time: {mean_recovery_time}ms")
    logger.info(f"Recovery distribution: {recovery_time_distribution}")
    logger.info(f"Random seed: {fixed_seed}")
    logger.info("")
    logger.info("Failure rate multipliers:")
    logger.info("  - CPU: 1.5x")
    logger.info("  - GPU_PASCAL: 1.5x")
    logger.info("  - VPU: 1.0x")
    logger.info("  - GPU_AMPERE: 0.5x")
    logger.info("=" * 80)
    
    # Validate paths
    if not os.path.exists(trace_path):
        logger.error(f"Error: Trace path does not exist: {trace_path}")
        sys.exit(1)
    
    if not os.path.exists(allowed_variants_path):
        logger.error(f"Error: Allowed variants path does not exist: {allowed_variants_path}")
        sys.exit(1)
    
    if not os.path.exists(profiling_data):
        logger.error(f"Error: Profiling data file does not exist: {profiling_data}")
        sys.exit(1)
    
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    os.makedirs('logs/latency', exist_ok=True)
    
    try:
        logger.info("\nInitializing simulator...")
        
        # Initialize simulator with failure parameters
        simulator = Simulator(
            job_sched_algo='infaas',
            logging_level=logging.INFO,
            trace_path=trace_path,
            mode='training',
            max_acc_per_type=0,
            predictors_max=predictors_max,
            n_qos_levels=1,
            random_runtimes=False,
            fixed_seed=fixed_seed,
            batching=True,
            model_assignment='infaas',
            batching_algo='infaas',
            profiling_data=profiling_data,
            allowed_variants_path=allowed_variants_path,
            max_batch_size=8,
            enable_failures=True,
            failure_rate=failure_rate,
            mean_recovery_time=mean_recovery_time,
            recovery_time_distribution=recovery_time_distribution
        )
        
        logger.info("Simulator initialized successfully!")
        logger.info("\nGenerating failure schedule...")
        
        # Generate failure schedule
        simulator.initialize_predictor_pool_and_failures()
        
        logger.info("\n" + "=" * 80)
        logger.info("Failure schedule generated successfully!")
        logger.info(f"Output file: {output_file}")
        logger.info("=" * 80)
        
        # Print summary statistics
        logger.info("\nSummary Statistics:")
        total_events = 0
        for acc_type in ['CPU', 'GPU_PASCAL', 'VPU', 'GPU_AMPERE']:
            predictor_ids = simulator.available_predictor_ids.get(acc_type, [])
            events_for_type = sum(len(simulator.failure_schedule.get(pid, [])) 
                                 for pid in predictor_ids)
            total_events += events_for_type
            logger.info(f"  {acc_type}: {len(predictor_ids)} predictors, {events_for_type} failure events")
        
        logger.info(f"\nTotal failure events: {total_events}")
        
    except Exception as e:
        logger.error(f"\nError during failure schedule generation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point for the script."""
    args = getargs()
    
    # If config file is provided, load parameters from it
    if args.config_file:
        if not os.path.exists(args.config_file):
            print(f"Error: Config file not found: {args.config_file}")
            sys.exit(1)
        
        with open(args.config_file) as cf:
            config = json.load(cf)
        
        trace_path = config.get('trace_path', args.trace_path)
        allowed_variants_path = config.get('allowed_variants', args.allowed_variants_path)
        profiling_data = config.get('profiling_data', args.profiling_data)
        failure_rate = config.get('failure_rate', args.failure_rate)
        mean_recovery_time = config.get('mean_recovery_time', args.mean_recovery_time)
        recovery_time_distribution = config.get('recovery_time_distribution', args.recovery_distribution)
        fixed_seed = config.get('seed', args.fixed_seed) if 'seed' in config else args.fixed_seed
        
        # Parse predictors_max - could be in config or from args
        if 'predictors_max' in config:
            predictors_max = config['predictors_max']
        else:
            predictors_max = [int(x) for x in args.predictors_max.split(',')]
    else:
        # Use command line arguments
        trace_path = args.trace_path
        allowed_variants_path = args.allowed_variants_path
        profiling_data = args.profiling_data
        predictors_max = [int(x) for x in args.predictors_max.split(',')]
        failure_rate = args.failure_rate
        mean_recovery_time = args.mean_recovery_time
        recovery_time_distribution = args.recovery_distribution
        fixed_seed = args.fixed_seed
    
    create_failure_schedule(
        trace_path=trace_path,
        allowed_variants_path=allowed_variants_path,
        profiling_data=profiling_data,
        predictors_max=predictors_max,
        failure_rate=failure_rate,
        mean_recovery_time=mean_recovery_time,
        recovery_time_distribution=recovery_time_distribution,
        fixed_seed=fixed_seed,
        output_file=args.output_file
    )


if __name__ == '__main__':
    main()

