"""
Phase Diagram Experiments
Map collapse depth × duration to identify point-of-no-return regions
"""

import numpy as np
import yaml
import json
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from sim import Universe25Sim
import pandas as pd


class PhaseDiagramExperiment:
    """Create phase diagrams showing recovery vs irreversibility regions"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.base_config = yaml.safe_load(f)
    
    def _force_collapse(self, sim: Universe25Sim, depth: float, duration: int):
        """Artificially create collapse conditions of specified depth and duration"""
        # Save original state
        original_norm = sim.world.norm_strength
        original_legibility = sim.world.legibility
        original_feed_capacity = sim.world.feed_capacity
        
        # Apply collapse: reduce norm_strength and legibility to depth
        sim.world.norm_strength = depth
        sim.world.legibility = depth * 0.8  # Legibility slightly lower
        
        # Also increase density (reduce feed capacity)
        sim.world.feed_capacity = max(5, int(original_feed_capacity * (1.0 - (1.0 - depth))))
        
        # Run for duration steps to let collapse effects propagate
        for _ in range(duration):
            sim.step()
        
        return sim
    
    def _measure_recovery(
        self,
        sim: Universe25Sim,
        intervention_type: str,
        intervention_strength: float,
        recovery_steps: int = 200,
    ) -> Dict:
        """Measure recovery success after intervention"""
        from hysteresis_experiments import HysteresisExperiment
        
        hysteresis_exp = HysteresisExperiment(self.config_path)
        hysteresis_exp._apply_intervention(sim, intervention_type, intervention_strength)
        
        # Measure baseline (post-collapse, pre-recovery)
        baseline = sim.metrics_history[-1] if sim.metrics_history else None
        baseline_norm = baseline.norm_strength if baseline else 0.0
        baseline_mentor = baseline.mentor_rate if baseline else 0.0
        baseline_trust = baseline.largest_component_fraction if baseline else 0.0
        
        # Run recovery phase
        recovery_metrics = []
        for _ in range(recovery_steps):
            metrics = sim.step()
            recovery_metrics.append({
                'norm_strength': metrics.norm_strength,
                'mentor_rate': metrics.mentor_rate,
                'mentor_rate_A': metrics.mentor_rate_A,
                'mentor_rate_S': metrics.mentor_rate_S,
                'trust_component': metrics.largest_component_fraction,
                'parent_willingness_A': metrics.mean_parent_willingness.get('A', 0),
                'parent_willingness_S': metrics.mean_parent_willingness.get('S', 0),
            })
        
        final = sim.metrics_history[-1] if sim.metrics_history else None
        
        # Calculate recovery metrics
        if final:
            norm_recovered = final.norm_strength > baseline_norm + 0.1
            mentor_recovered = final.mentor_rate > baseline_mentor + 0.01
            trust_recovered = final.largest_component_fraction > baseline_trust + 0.1
            
            # Check cohort divergence
            mentor_divergence = abs(final.mentor_rate_A - final.mentor_rate_S)
            willingness_divergence = abs(final.mean_parent_willingness.get('A', 0) - 
                                        final.mean_parent_willingness.get('S', 0))
            
            # Recovery time (steps to reach norm > 0.5)
            recovery_time = None
            for i, m in enumerate(recovery_metrics):
                if m['norm_strength'] > 0.5:
                    recovery_time = i + 1
                    break
            
            return {
                'norm_recovered': norm_recovered,
                'mentor_recovered': mentor_recovered,
                'trust_recovered': trust_recovered,
                'norm_final': final.norm_strength,
                'mentor_final': final.mentor_rate,
                'mentor_A_final': final.mentor_rate_A,
                'mentor_S_final': final.mentor_rate_S,
                'trust_final': final.largest_component_fraction,
                'parent_willingness_A_final': final.mean_parent_willingness.get('A', 0),
                'parent_willingness_S_final': final.mean_parent_willingness.get('S', 0),
                'mentor_divergence': mentor_divergence,
                'willingness_divergence': willingness_divergence,
                'recovery_time': recovery_time,
                'recovery_full': recovery_metrics,
            }
        
        return {
            'norm_recovered': False,
            'mentor_recovered': False,
            'trust_recovered': False,
        }
    
    def run_phase_diagram_sweep(
        self,
        depth_range: Tuple[float, float] = (0.1, 0.8),
        depth_steps: int = 8,
        duration_range: Tuple[int, int] = (10, 200),
        duration_steps: int = 10,
        seeds_per_point: int = 5,
        intervention_type: str = "combined",
        intervention_strength: float = 1.0,
        recovery_steps: int = 200,
    ) -> Dict:
        """Sweep collapse depth × duration to create phase diagram"""
        
        depths = np.linspace(depth_range[0], depth_range[1], depth_steps)
        durations = np.linspace(duration_range[0], duration_range[1], duration_steps, dtype=int)
        
        results = []
        
        print(f"Running phase diagram sweep: {len(depths)} depths × {len(durations)} durations × {seeds_per_point} seeds")
        print(f"Total runs: {len(depths) * len(durations) * seeds_per_point}")
        
        total_runs = len(depths) * len(durations) * seeds_per_point
        current_run = 0
        
        for depth in depths:
            for duration in durations:
                print(f"\nTesting depth={depth:.2f}, duration={duration}")
                
                point_results = []
                
                for seed in range(seeds_per_point):
                    current_run += 1
                    if current_run % 10 == 0:
                        print(f"  Progress: {current_run}/{total_runs} ({100*current_run/total_runs:.1f}%)")
                    
                    # Create base simulation
                    sim = Universe25Sim(config_path=self.config_path, seed=seed)
                    sim.run(timesteps=100)  # Initial warm-up
                    
                    # Force collapse
                    sim = self._force_collapse(sim, depth, duration)
                    
                    # Measure recovery
                    recovery = self._measure_recovery(
                        sim,
                        intervention_type=intervention_type,
                        intervention_strength=intervention_strength,
                        recovery_steps=recovery_steps,
                    )
                    
                    point_results.append({
                        'seed': seed,
                        'depth': depth,
                        'duration': duration,
                        **recovery,
                    })
                
                # Aggregate point results
                avg_result = {
                    'depth': depth,
                    'duration': duration,
                    'norm_recovery_rate': np.mean([r['norm_recovered'] for r in point_results]),
                    'mentor_recovery_rate': np.mean([r['mentor_recovered'] for r in point_results]),
                    'trust_recovery_rate': np.mean([r['trust_recovered'] for r in point_results]),
                    'avg_norm_final': np.mean([r.get('norm_final', 0) for r in point_results]),
                    'avg_mentor_final': np.mean([r.get('mentor_final', 0) for r in point_results]),
                    'avg_mentor_A_final': np.mean([r.get('mentor_A_final', 0) for r in point_results]),
                    'avg_mentor_S_final': np.mean([r.get('mentor_S_final', 0) for r in point_results]),
                    'avg_mentor_divergence': np.mean([r.get('mentor_divergence', 0) for r in point_results]),
                    'avg_willingness_divergence': np.mean([r.get('willingness_divergence', 0) for r in point_results]),
                    'avg_recovery_time': np.mean([r['recovery_time'] for r in point_results if r.get('recovery_time')]),
                }
                
                results.append(avg_result)
        
        return {
            'intervention_type': intervention_type,
            'intervention_strength': intervention_strength,
            'depth_range': depth_range,
            'duration_range': duration_range,
            'seeds_per_point': seeds_per_point,
            'results': results,
        }
    
    def create_phase_diagram_dataframe(self, sweep_results: Dict) -> pd.DataFrame:
        """Convert sweep results to DataFrame for plotting"""
        df = pd.DataFrame(sweep_results['results'])
        return df
    
    def identify_irreversible_regions(
        self,
        df: pd.DataFrame,
        threshold_recovery_rate: float = 0.3
    ) -> Dict:
        """Identify regions where recovery is consistently impossible"""
        
        # Points where recovery rate is below threshold
        irreversible_norm = df[df['norm_recovery_rate'] < threshold_recovery_rate]
        irreversible_mentor = df[df['mentor_recovery_rate'] < threshold_recovery_rate]
        irreversible_trust = df[df['trust_recovery_rate'] < threshold_recovery_rate]
        
        return {
            'irreversible_norm_regions': irreversible_norm[['depth', 'duration']].values.tolist(),
            'irreversible_mentor_regions': irreversible_mentor[['depth', 'duration']].values.tolist(),
            'irreversible_trust_regions': irreversible_trust[['depth', 'duration']].values.tolist(),
            'point_of_no_return_norm': irreversible_norm['depth'].min() if len(irreversible_norm) > 0 else None,
            'point_of_no_return_mentor': irreversible_mentor['depth'].min() if len(irreversible_mentor) > 0 else None,
        }
    
    def save_results(self, results: Dict, output_path: str):
        """Save phase diagram results"""
        output_dir = Path(output_path).parent
        output_dir.mkdir(exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nResults saved to {output_path}")


def main():
    """Run phase diagram experiments"""
    experiment = PhaseDiagramExperiment()
    
    print("="*60)
    print("PHASE DIAGRAM EXPERIMENTS")
    print("Mapping collapse depth × duration to recovery regions")
    print("="*60)
    
    # Run sweep with combined intervention
    results = experiment.run_phase_diagram_sweep(
        depth_range=(0.1, 0.8),
        depth_steps=7,
        duration_range=(20, 150),
        duration_steps=8,
        seeds_per_point=3,  # Fewer seeds for faster initial run
        intervention_type="combined",
        intervention_strength=1.0,
        recovery_steps=200,
    )
    
    # Convert to DataFrame
    df = experiment.create_phase_diagram_dataframe(results)
    
    # Identify irreversible regions
    irreversible = experiment.identify_irreversible_regions(df, threshold_recovery_rate=0.3)
    
    print("\n" + "="*60)
    print("IRREVERSIBLE REGIONS ANALYSIS")
    print("="*60)
    print(f"Points where norm doesn't recover: {len(irreversible['irreversible_norm_regions'])}")
    print(f"Points where mentor rate doesn't recover: {len(irreversible['irreversible_mentor_regions'])}")
    print(f"Points where trust doesn't recover: {len(irreversible['irreversible_trust_regions'])}")
    
    if irreversible['point_of_no_return_norm']:
        print(f"\nPoint of no return (norm): depth < {irreversible['point_of_no_return_norm']:.2f}")
    
    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    experiment.save_results(results, output_dir / "phase_diagram_results.json")
    experiment.save_results(irreversible, output_dir / "phase_diagram_irreversible.json")
    
    # Save DataFrame
    df.to_csv(output_dir / "phase_diagram_data.csv", index=False)
    print(f"\nDataFrame saved to {output_dir / 'phase_diagram_data.csv'}")


if __name__ == "__main__":
    main()

