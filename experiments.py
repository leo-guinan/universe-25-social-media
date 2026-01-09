"""
Experiment Runner for Universe-25 Simulation
Runs multiple regime experiments and collects results
"""

import numpy as np
import yaml
from typing import List, Dict, Optional
from sim import Universe25Sim, Metrics
import json
from pathlib import Path


class ExperimentRunner:
    """Run and collect simulation experiments"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.base_config = yaml.safe_load(f)
    
    def _modify_config(self, regime: str, output_path: str):
        """Create modified config for specific regime"""
        config = self.base_config.copy()
        
        if regime == "A":  # Attention-heavy
            config['ranking_weights'] = {
                'w_engage': 0.35,
                'w_conflict': 0.35,
                'w_trust': 0.15,
                'w_novelty': 0.15
            }
            config['ranking_weights_high_density'] = {
                'w_engage': 0.30,
                'w_conflict': 0.45,
                'w_trust': 0.10,
                'w_novelty': 0.15
            }
        
        elif regime == "B":  # Trust-heavy
            config['ranking_weights'] = {
                'w_engage': 0.20,
                'w_conflict': 0.10,
                'w_trust': 0.50,
                'w_novelty': 0.20
            }
            config['ranking_weights_high_density'] = {
                'w_engage': 0.20,
                'w_conflict': 0.15,
                'w_trust': 0.45,
                'w_novelty': 0.20
            }
        
        elif regime == "C":  # Dynamic density shift (default)
            # Use default config as-is
            pass
        
        # Save modified config
        with open(output_path, 'w') as f:
            yaml.dump(config, f)
        
        return output_path
    
    def run_single_simulation(self, regime: str, seed: int, timesteps: Optional[int] = None) -> List[Metrics]:
        """Run a single simulation with given regime and seed"""
        # Create regime-specific config
        config_path = f"config_{regime}.yaml"
        self._modify_config(regime, config_path)
        
        # Run simulation
        sim = Universe25Sim(config_path=config_path, seed=seed)
        if timesteps is None:
            timesteps = self.base_config['simulation']['timesteps']
        
        metrics = sim.run(timesteps=timesteps)
        
        return metrics
    
    def run_regime_experiment(
        self, 
        regime: str, 
        seeds: Optional[int] = None,
        timesteps: Optional[int] = None
    ) -> Dict:
        """Run multiple seeds for a given regime"""
        if seeds is None:
            seeds = self.base_config['simulation']['seeds']
        if timesteps is None:
            timesteps = self.base_config['simulation']['timesteps']
        
        all_results = []
        
        print(f"Running regime {regime} with {seeds} seeds...")
        
        for seed in range(seeds):
            if (seed + 1) % 10 == 0:
                print(f"  Seed {seed + 1}/{seeds}")
            
            metrics = self.run_single_simulation(regime, seed, timesteps)
            
            # Convert metrics to dictionaries
            metrics_dicts = [m.to_dict() for m in metrics]
            all_results.append(metrics_dicts)
        
        return {
            'regime': regime,
            'seeds': seeds,
            'timesteps': timesteps,
            'results': all_results
        }
    
    def run_all_regimes(
        self,
        regimes: List[str] = ['A', 'B', 'C'],
        seeds: Optional[int] = None,
        timesteps: Optional[int] = None
    ) -> Dict:
        """Run all regime experiments"""
        all_experiments = {}
        
        for regime in regimes:
            print(f"\n{'='*60}")
            print(f"Running Regime {regime}")
            print(f"{'='*60}")
            experiment = self.run_regime_experiment(regime, seeds, timesteps)
            all_experiments[regime] = experiment
        
        return all_experiments
    
    def save_results(self, results: Dict, output_path: str):
        """Save experiment results to JSON"""
        # Convert to JSON-serializable format
        json_results = json.dumps(results, indent=2, default=str)
        
        with open(output_path, 'w') as f:
            f.write(json_results)
        
        print(f"Results saved to {output_path}")
    
    def load_results(self, input_path: str) -> Dict:
        """Load experiment results from JSON"""
        with open(input_path, 'r') as f:
            return json.load(f)


def main():
    """Run all experiments"""
    runner = ExperimentRunner()
    
    # Run all three regimes
    results = runner.run_all_regimes(
        regimes=['A', 'B', 'C'],
        seeds=50,
        timesteps=300
    )
    
    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    runner.save_results(results, output_dir / "experiments.json")
    
    print("\n" + "="*60)
    print("All experiments complete!")
    print("="*60)


if __name__ == "__main__":
    main()

