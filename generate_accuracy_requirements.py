import os
import random
import numpy as np
import argparse


def read_variants_from_file(filename):
    """Read model variants and their accuracies from a file."""
    model_variants = {}
    isi_name = filename.split('/')[-1]
    
    if os.path.exists(filename):
        with open(filename, mode='r') as rf:
            for line in rf.readlines():
                parts = line.rstrip('\n').split(',')
                model_variant = parts[0]
                accuracy = float(parts[1])
                model_variants[model_variant] = accuracy
    else:
        print(f'Warning: variant file not found: {filename}')
    
    return model_variants


def get_accuracy_levels(model_variants):
    """Get sorted list of unique accuracy levels."""
    return sorted(list(set(model_variants.values())))


def generate_accuracy_requirement(accuracy_levels, model_variants, distribution='proportional'):
    """Generate an accuracy requirement based on available accuracy levels."""
    if len(accuracy_levels) == 0:
        return 100.0
    
    if distribution == 'uniform':
        return random.choice(accuracy_levels)
    
    elif distribution == 'weighted_low':
        weights = [1.0 / (i + 1) for i in range(len(accuracy_levels))]
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        return np.random.choice(accuracy_levels, p=weights)
    
    elif distribution == 'weighted_high':
        weights = [(i + 1) for i in range(len(accuracy_levels))]
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        return np.random.choice(accuracy_levels, p=weights)
    
    elif distribution == 'proportional':
        # Count variants at each accuracy level
        accuracy_counts = {}
        for variant, acc in model_variants.items():
            accuracy_counts[acc] = accuracy_counts.get(acc, 0) + 1
        
        weights = [accuracy_counts[acc] for acc in accuracy_levels]
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        return np.random.choice(accuracy_levels, p=weights)
    
    else:
        return random.choice(accuracy_levels)


def pregenerate_accuracy_for_trace(trace_path, variants_path, output_path=None, 
                                    distribution='proportional', seed=42):
    """
    Pre-generate accuracy requirements for all trace files.
    
    Args:
        trace_path: Path to directory containing trace files (e.g., traces/twitter/asplos/normal_load/300/)
        variants_path: Path to directory containing variant files (e.g., traces/model_variants/)
        output_path: Path to save modified trace files. If None, overwrites originals.
        distribution: Distribution for generating accuracy ('uniform', 'weighted_low', 'weighted_high', 'proportional')
        seed: Random seed for reproducibility
    """
    # Set random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    
    if output_path is None:
        output_path = trace_path
    
    os.makedirs(output_path, exist_ok=True)
    
    # Get list of trace files
    trace_files = sorted(os.listdir(trace_path))
    
    for file in trace_files:
        filename = file.split('/')[-1]
        if '.' not in filename:
            # It's a directory
            continue
        
        parts = filename.split('.')
        if len(parts) != 2:
            continue
        
        isi_name, extension = parts
        if extension != 'txt':
            continue
        
        # Load model variants for this ISI
        variant_file = os.path.join(variants_path, isi_name)
        model_variants = read_variants_from_file(variant_file)
        
        if len(model_variants) == 0:
            print(f'Warning: No variants found for {isi_name}, skipping...')
            continue
        
        accuracy_levels = get_accuracy_levels(model_variants)
        print(f'Processing {file} - {len(model_variants)} variants, accuracy levels: {accuracy_levels}')
        
        input_filepath = os.path.join(trace_path, file)
        output_filepath = os.path.join(output_path, file)
        
        lines_to_write = []
        requests_processed = 0
        
        with open(input_filepath, mode='r') as readfile:
            for line in readfile:
                line = line.rstrip('\n')
                
                if not line.strip() or line.strip().startswith('#'):
                    # Keep empty/comment lines as is
                    lines_to_write.append(line)
                    continue
                
                fields = line.split(',')
                
                # Always regenerate accuracy requirement (overwrite if exists)
                # Take only first 3 fields (start_time, qos_level, deadline)
                base_fields = ','.join(fields[:3])
                
                # Generate new accuracy requirement
                accuracy = generate_accuracy_requirement(accuracy_levels, model_variants, 
                                                        distribution=distribution)
                new_line = f'{base_fields},{int(accuracy)}'
                lines_to_write.append(new_line)
                
                requests_processed += 1
        
        # Write the updated trace file
        with open(output_filepath, mode='w') as writefile:
            for line in lines_to_write:
                writefile.write(line + '\n')
        
        print(f'  -> {requests_processed} requests processed')
        print(f'  -> Saved to: {output_filepath}')
    
    print(f'\nDone! Pre-generated accuracy requirements saved to: {output_path}')


def main():
    parser = argparse.ArgumentParser(description='Pre-generate accuracy requirements for trace files')
    parser.add_argument('--trace-path', type=str, required=True,
                        help='Path to directory containing trace files')
    parser.add_argument('--variants-path', type=str, required=True,
                        help='Path to directory containing model variant files')
    parser.add_argument('--output-path', type=str, default=None,
                        help='Path to save modified trace files (default: overwrite originals)')
    parser.add_argument('--distribution', type=str, default='proportional',
                        choices=['uniform', 'weighted_low', 'weighted_high', 'proportional'],
                        help='Distribution for generating accuracy requirements')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    pregenerate_accuracy_for_trace(
        trace_path=args.trace_path,
        variants_path=args.variants_path,
        output_path=args.output_path,
        distribution=args.distribution,
        seed=args.seed
    )


# python generate_accuracy_requirements.py --trace-path traces/twitter/asplos/medium-normal_load/300/ --variants-path traces/model_variants/ --distribution weighted_low --seed 42 --output-path traces/twitter/asplos/medium-normal_load/300_weighted_low 
# 
# # python generate_accuracy_requirements.py --trace-path traces/twitter/asplos/zipf_exponential_bursty/300/ --variants-path traces/model_variants/ --distribution uniform --seed 42 --output-path traces/twitter/asplos/zipf_exponential_bursty/300_uniform

# python generate_accuracy_requirements.py --trace-path traces/twitter/asplos/medium-normal_load/300/ --variants-path traces/model_variants/ --distribution uniform --seed 42 --output-path traces/twitter/asplos/medium-normal_load/300_uniform 

if __name__ == '__main__':
    main()

