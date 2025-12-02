#!/usr/bin/env python3
"""
Example script demonstrating the predictor failure and recovery system.

This script shows how to:
1. Create a simulator with failures enabled
2. Generate or load a failure schedule
3. Run a simulation with failures
4. Analyze failure statistics
"""

import logging
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.simulator import Simulator

def run_simulation_with_failures(
    trace_path='traces/model_variants/',
    allowed_variants_path='traces/model_variants/',
    profiling_data='profiling/aggregate_profiled.csv',
    failure_rate=0.00003,
    mean_recovery_time=5000,
    recovery_distribution='exponential',
    generate_new_schedule=True
):
    """
    Run a simulation with predictor failures enabled.
    
    Args:
        trace_path: Path to request trace files
        allowed_variants_path: Path to allowed model variants
        profiling_data: Path to profiling data CSV
        failure_rate: Probability of failure per millisecond
        mean_recovery_time: Mean time to recovery in milliseconds
        recovery_distribution: 'exponential', 'uniform', or 'constant'
        generate_new_schedule: If True, generate new schedule; else load existing
    """
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("=" * 80)
    print("Predictor Failure Simulation Example")
    print("=" * 80)
    
    # Create simulator with failures enabled
    print("\n[1/5] Creating simulator with failures enabled...")
    simulator = Simulator(
        job_sched_algo='canary_routing',
        logging_level=logging.INFO,
        trace_path=trace_path,
        mode='training',
        predictors_max=[10, 10, 10, 10],  # CPU, GPU_AMPERE, VPU, GPU_PASCAL
        n_qos_levels=1,
        batching=True,
        batching_algo='infaas',
        model_assignment='ilp',
        profiling_data=profiling_data,
        allowed_variants_path=allowed_variants_path,
        max_batch_size=8,
        enable_failures=True,
        failure_rate=failure_rate,
        mean_recovery_time=mean_recovery_time,
        recovery_time_distribution=recovery_distribution
    )
    
    print(f"  Failure rate: {failure_rate} per ms")
    print(f"  Mean recovery time: {mean_recovery_time} ms")
    print(f"  Recovery distribution: {recovery_distribution}")
    
    # Generate or load failure schedule
    print("\n[2/5] Setting up failure schedule...")
    if generate_new_schedule:
        print("  Generating new failure schedule...")
        simulator.initialize_predictor_pool_and_failures()
        print("  Schedule generated and saved to traces/predictor_failure_schedule.csv")
    else:
        print("  Loading existing failure schedule...")
        simulator.load_failure_schedule_from_csv('traces/predictor_failure_schedule.csv')
        print("  Schedule loaded successfully")
    
    # Run simulation
    print("\n[3/5] Running simulation...")
    print("  This may take a while...")
    
    try:
        # Run for a limited time or until completion
        simulator.simulate_until(100000)  # Run for 100 seconds of simulation time
        print("  Simulation completed!")
    except KeyboardInterrupt:
        print("\n  Simulation interrupted by user")
    except Exception as e:
        print(f"\n  Simulation error: {e}")
        import traceback
        traceback.print_exc()
    
    # Print basic statistics
    print("\n[4/5] Basic Statistics:")
    print(f"  Total requests processed: {simulator.completed_requests}")
    print(f"  Successful requests: {simulator.successful_requests}")
    print(f"  Failed requests: {simulator.failed_requests}")
    
    if simulator.successful_requests + simulator.failed_requests > 0:
        success_rate = simulator.successful_requests / (simulator.successful_requests + simulator.failed_requests) * 100
        print(f"  Success rate: {success_rate:.2f}%")
    else:
        print("  No requests completed")
    
    # Print failure statistics
    print("\n[5/5] Failure Statistics:")
    simulator.print_failure_statistics()
    
    print("\n" + "=" * 80)
    print("Simulation Complete!")
    print("=" * 80)
    
    return simulator


def main():
    """Main function with example usage"""
    
    print("""
This script demonstrates the predictor failure and recovery system.
You can modify the parameters below to test different failure scenarios.
    """)
    
    # Example 1: Low failure rate (realistic)
    print("\n### Example 1: Low Failure Rate (Realistic) ###\n")
    simulator1 = run_simulation_with_failures(
        failure_rate=0.00003,  # ~3 failures per 100 seconds
        mean_recovery_time=5000,  # 5 seconds to recover
        recovery_distribution='exponential',
        generate_new_schedule=True
    )
    
    # Uncomment to run more examples:
    
    # # Example 2: High failure rate (stress test)
    # print("\n### Example 2: High Failure Rate (Stress Test) ###\n")
    # simulator2 = run_simulation_with_failures(
    #     failure_rate=0.001,  # Very high failure rate
    #     mean_recovery_time=2000,  # 2 seconds to recover
    #     recovery_distribution='constant',
    #     generate_new_schedule=True
    # )
    
    # # Example 3: Load existing schedule
    # print("\n### Example 3: Load Existing Schedule ###\n")
    # simulator3 = run_simulation_with_failures(
    #     failure_rate=0.00003,  # (ignored when loading)
    #     mean_recovery_time=5000,  # (ignored when loading)
    #     recovery_distribution='exponential',  # (ignored when loading)
    #     generate_new_schedule=False
    # )


if __name__ == '__main__':
    main()

