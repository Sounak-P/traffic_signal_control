# DCRNN Hyperparameter Tuning System

This hyperparameter tuning system automatically tests different hyperparameter combinations for the DCRNN traffic signal control model, captures comprehensive performance metrics, monitors system resources, and generates detailed visualizations and reports.

## Features

### 🔍 Hyperparameter Search
- **Systematic grid search** across key hyperparameters
- **Random sampling** for large search spaces
- **Configurable experiment limits** to manage computation time

### 📊 Performance Monitoring
- **Traffic metrics**: waiting time, speed, queue length, total stopped vehicles
- **Training metrics**: convergence analysis, stability scores
- **System metrics**: CPU usage, memory consumption, execution time

### 📈 Comprehensive Visualizations
- Performance vs hyperparameters analysis
- System resource usage plots
- Correlation matrices
- Best configuration analysis
- Time vs performance trade-offs

### 💾 Data Management
- **JSON results storage** for detailed analysis
- **CSV exports** of simulation data
- **Model checkpoints** for best configurations
- **Automated cleanup** to prevent storage issues

## Hyperparameters Tested

| Parameter | Description | Values Tested |
|-----------|-------------|---------------|
| `hid_dim` | Hidden dimension size | [64, 128, 256] |
| `max_diffusion_step` | DCRNN diffusion steps | [3, 5, 8] |
| `num_rnn_layers` | Number of RNN layers | [1, 2] |
| `k` | Graph connectivity parameter | [3, 5, 8] |
| `hops` | Message passing hops | [1, 2, 3] |
| `num_episodes` | Training episodes | [20, 50] |

## Performance Metrics Captured

### Traffic Performance
- **Mean waiting time**: Average vehicle waiting time
- **Total stopped vehicles**: Number of stopped vehicles
- **Mean speed**: Average vehicle speed
- **Convergence episode**: When training stabilizes
- **Stability score**: Variance in final performance

### System Performance
- **Training time**: Time to complete training
- **Evaluation time**: Time for inference
- **Peak memory usage**: Maximum memory consumption
- **CPU utilization**: Processing load

## Installation

1. Install additional dependencies:
```bash
pip install -r hyperparameter_tuning_requirements.txt
```

2. Ensure SUMO-RL dependencies are installed:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
```bash
python run_hyperparameter_tuning.py
```

### Custom Configuration
```python
from experiments.hyperparameter_tuning_dcrnn import HyperparameterTuner

tuner = HyperparameterTuner()

# Modify hyperparameter grid
tuner.hyperparameter_grid = {
    'hid_dim': [128, 256, 512],
    'max_diffusion_step': [5, 10],
    # ... other parameters
}

# Run with custom experiment count
tuner.run_hyperparameter_search(max_experiments=50)
```

## Output Structure

```
hyperparameter_tuning_results/
├── hyperparameter_results.json          # Complete results database
├── hyperparameter_tuning_report.txt     # Summary report
├── performance_vs_hyperparameters.png   # Performance analysis plots
├── system_metrics.png                   # Resource usage analysis
├── correlation_matrix.png               # Parameter correlation
├── best_performance_analysis.png        # Top configurations
├── time_vs_performance.png              # Efficiency analysis
├── result_train_0.csv                   # Training data (experiment 0)
├── result_eval_0.csv                    # Evaluation data (experiment 0)
├── models_0/                            # Saved models (experiment 0)
│   ├── A0_model_dcrnn.pth
│   ├── A1_model_dcrnn.pth
│   └── ...
└── ...
```

## Key Metrics for Traffic Optimization

### Primary Objectives
1. **Minimize waiting time** - Reduce vehicle delays
2. **Maximize throughput** - Increase traffic flow
3. **Improve stability** - Consistent performance

### Secondary Considerations
1. **Training efficiency** - Faster convergence
2. **Resource usage** - Memory and CPU optimization
3. **Scalability** - Performance with larger networks

## Interpreting Results

### Best Configuration Selection
The system ranks configurations by:
1. **Mean waiting time** (primary - lower is better)
2. **Stability score** (secondary - lower variance is better)
3. **Training efficiency** (tertiary - faster is better)

### Hyperparameter Insights
- **`hid_dim`**: Higher values may improve capacity but increase computation
- **`max_diffusion_step`**: More steps allow better information propagation
- **`num_rnn_layers`**: Deeper networks may capture temporal patterns better
- **`k` and `hops`**: Control spatial information sharing between signals

### Performance Trade-offs
- **Accuracy vs Speed**: Larger models perform better but train slower
- **Memory vs Performance**: Complex models use more memory
- **Stability vs Optimization**: Some configurations converge faster but less stably

## Customization Options

### Modifying Search Space
```python
# In hyperparameter_tuning_dcrnn.py
def define_hyperparameter_grid(self):
    self.hyperparameter_grid = {
        'hid_dim': [64, 128, 256, 512],  # Add more values
        'max_diffusion_step': [1, 3, 5, 8, 10],  # Expand range
        # Add new parameters
        'learning_rate': [0.001, 0.005, 0.01],
    }
```

### Adjusting Simulation Parameters
```python
# In setup_environment method
env = sumo_rl.parallel_env(
    num_seconds=3000,  # Longer episodes
    begin_time=200,    # Extended warm-up
    reward_fn="custom_reward"  # Different objective
)
```

### Adding Custom Metrics
```python
def extract_traffic_metrics(self, csv_file):
    # Add custom metric extraction
    metrics['custom_score'] = self.calculate_custom_score(df)
    return metrics
```

## Troubleshooting

### Common Issues
1. **Memory errors**: Reduce `max_experiments` or `hid_dim` values
2. **SUMO connection issues**: Check SUMO installation and PATH
3. **Slow execution**: Use smaller `num_episodes` for initial testing
4. **No visualizations**: Ensure matplotlib backend is compatible

### Performance Optimization
1. **Use GPU**: Ensure CUDA is available for faster training
2. **Parallel execution**: Consider running multiple experiments in parallel
3. **Early stopping**: Implement convergence-based early stopping

## Advanced Usage

### Distributed Tuning
For large-scale hyperparameter search, consider:
- Ray Tune integration
- Kubernetes job scheduling
- Multi-GPU setups

### Custom Optimization Objectives
Implement multi-objective optimization:
- Pareto frontier analysis
- Weighted objective functions
- Constraint satisfaction

## Contributing

To add new hyperparameters or metrics:
1. Update `define_hyperparameter_grid()`
2. Modify model initialization in `run_single_experiment()`
3. Add metric extraction in `extract_traffic_metrics()`
4. Update visualization functions as needed

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review the original DCRNN paper for theoretical background
3. Examine the SUMO-RL documentation for environment details 