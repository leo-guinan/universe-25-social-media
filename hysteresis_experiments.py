"""
Hysteresis and Recovery Experiments
Tests the irrecoverability hypothesis: once social fabric breaks, can it recover?
"""

import numpy as np
import yaml
import json
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from sim import Universe25Sim, Metrics
from dataclasses import asdict


class HysteresisExperiment:
    """Run collapse → intervention → recovery experiments"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.base_config = yaml.safe_load(f)
    
    def _check_collapse_condition(self, sim: Universe25Sim) -> Tuple[bool, Dict]:
        """Check if collapse conditions are met"""
        if not sim.metrics_history:
            return False, {}
        
        latest = sim.metrics_history[-1]
        
        conditions = {
            'norm_strength_low': latest.norm_strength < 0.2,
            'trust_component_low': latest.largest_component_fraction < 0.3,
            'mentor_rate_low': latest.mentor_rate < 0.01,  # Less than 1% of agents parent
        }
        
        collapsed = any(conditions.values())
        
        return collapsed, conditions
    
    def _apply_intervention(self, sim: Universe25Sim, intervention_type: str, 
                           strength: float = 1.0):
        """Apply recovery intervention"""
        if intervention_type == "increase_feed_slots":
            # Reduce density by increasing feed capacity
            original_slots = sim.world.feed_capacity
            new_slots = int(original_slots * (1.0 + strength))
            sim.world.feed_capacity = new_slots
            print(f"  Intervention: Increased feed slots from {original_slots} to {new_slots}")
        
        elif intervention_type == "trust_heavy_algorithm":
            # Switch to trust-heavy ranking
            sim.world.ranking_weights = {
                'w_engage': 0.15,
                'w_conflict': 0.05,
                'w_trust': 0.60,
                'w_novelty': 0.20
            }
            print(f"  Intervention: Switched to trust-heavy algorithm")
        
        elif intervention_type == "runway_subsidy":
            # Give runway boost to scarcity cohort
            for agent in sim.agents.values():
                if agent.alive and agent.cohort.value == 'S':
                    agent.runway += strength * 50.0  # Boost runway
            print(f"  Intervention: Subsidized scarcity cohort runway by {strength * 50.0}")
        
        elif intervention_type == "boost_norms":
            # Directly boost norm strength and legibility
            sim.world.norm_strength = min(1.0, sim.world.norm_strength + strength * 0.3)
            sim.world.legibility = min(1.0, sim.world.legibility + strength * 0.2)
            print(f"  Intervention: Boosted norm_strength by {strength * 0.3}, "
                  f"legibility by {strength * 0.2}")
        
        elif intervention_type == "combined":
            # Apply all interventions at reduced strength
            self._apply_intervention(sim, "increase_feed_slots", strength * 0.5)
            self._apply_intervention(sim, "trust_heavy_algorithm", 1.0)
            self._apply_intervention(sim, "runway_subsidy", strength * 0.3)
            self._apply_intervention(sim, "boost_norms", strength * 0.5)
    
    def run_collapse_experiment(
        self,
        seed: int,
        max_steps_before_collapse: int = 500,
        intervention_type: Optional[str] = None,
        intervention_strength: float = 1.0,
        recovery_steps: int = 200,
        collapse_threshold_norm: float = 0.2,
        collapse_threshold_component: float = 0.3,
        collapse_threshold_mentor: float = 0.01,
    ) -> Dict:
        """Run single collapse → intervention → recovery sequence"""
        
        # Phase 1: Run to collapse
        sim = Universe25Sim(config_path=self.config_path, seed=seed)
        
        collapse_step = None
        collapse_conditions = {}
        
        print(f"\nRunning to collapse (seed {seed})...")
        for step in range(max_steps_before_collapse):
            metrics = sim.step()
            
            collapsed, conditions = self._check_collapse_condition(sim)
            if collapsed:
                collapse_step = step + 1
                collapse_conditions = conditions
                print(f"  Collapse detected at step {collapse_step}")
                print(f"  Conditions: {conditions}")
                break
        
        if collapse_step is None:
            print(f"  No collapse detected within {max_steps_before_collapse} steps")
            # Use latest metrics anyway
            collapse_step = len(sim.metrics_history)
            collapse_conditions = {'timeout': True}
        
        collapse_metrics = sim.metrics_history[-1] if sim.metrics_history else None
        
        # Phase 2: Apply intervention and measure recovery
        recovery_metrics = []
        
        if intervention_type:
            print(f"\nApplying intervention: {intervention_type}...")
            self._apply_intervention(sim, intervention_type, intervention_strength)
            intervention_step = len(sim.metrics_history)
            
            # Run recovery phase
            print(f"Running recovery phase ({recovery_steps} steps)...")
            for _ in range(recovery_steps):
                metrics = sim.step()
                recovery_metrics.append(metrics.to_dict())
            
            recovery_final = sim.metrics_history[-1] if sim.metrics_history else None
        else:
            intervention_step = None
            recovery_final = None
        
        return {
            'seed': seed,
            'collapse_step': collapse_step,
            'collapse_conditions': collapse_conditions,
            'collapse_metrics': collapse_metrics.to_dict() if collapse_metrics else None,
            'intervention_type': intervention_type,
            'intervention_strength': intervention_strength,
            'intervention_step': intervention_step,
            'recovery_steps': recovery_steps,
            'recovery_metrics': recovery_metrics,
            'recovery_final': recovery_final.to_dict() if recovery_final else None,
            'full_history': [m.to_dict() for m in sim.metrics_history],
        }
    
    def run_intervention_comparison(
        self,
        seeds: int = 20,
        intervention_types: List[str] = None,
        intervention_strength: float = 1.0,
        **kwargs
    ) -> Dict:
        """Compare different interventions across multiple seeds"""
        
        if intervention_types is None:
            intervention_types = [
                None,  # No intervention (control)
                "increase_feed_slots",
                "trust_heavy_algorithm",
                "runway_subsidy",
                "boost_norms",
                "combined",
            ]
        
        all_results = {}
        
        for intervention in intervention_types:
            print(f"\n{'='*60}")
            print(f"Testing intervention: {intervention or 'NONE (control)'}")
            print(f"{'='*60}")
            
            results = []
            for seed in range(seeds):
                result = self.run_collapse_experiment(
                    seed=seed,
                    intervention_type=intervention,
                    intervention_strength=intervention_strength,
                    **kwargs
                )
                results.append(result)
            
            all_results[intervention or 'none'] = results
        
        return {
            'intervention_types': intervention_types,
            'seeds_per_intervention': seeds,
            'results': all_results,
        }
    
    def analyze_recovery(self, experiment_results: Dict) -> Dict:
        """Analyze recovery success metrics"""
        analysis = {}
        
        for intervention, results in experiment_results['results'].items():
            recovery_success = {
                'norm_recovered': [],
                'trust_recovered': [],
                'mentor_recovered': [],
                'recovery_time': [],
            }
            
            for result in results:
                if not result['recovery_final']:
                    continue
                
                collapse = result['collapse_metrics']
                recovery = result['recovery_final']
                
                # Check if metrics improved
                norm_improved = recovery['norm_strength'] > collapse['norm_strength'] + 0.1
                trust_improved = recovery['largest_component_fraction'] > collapse['largest_component_fraction'] + 0.1
                mentor_improved = recovery['mentor_rate'] > collapse['mentor_rate'] + 0.01
                
                recovery_success['norm_recovered'].append(norm_improved)
                recovery_success['trust_recovered'].append(trust_improved)
                recovery_success['mentor_recovered'].append(mentor_improved)
                
                # Recovery time (steps until norm > 0.5)
                if result['recovery_metrics']:
                    recovery_time = None
                    for i, m in enumerate(result['recovery_metrics']):
                        if m['norm_strength'] > 0.5:
                            recovery_time = i + 1
                            break
                    recovery_success['recovery_time'].append(recovery_time)
            
            # Calculate averages
            analysis[intervention] = {
                'norm_recovery_rate': np.mean(recovery_success['norm_recovered']) if recovery_success['norm_recovered'] else 0.0,
                'trust_recovery_rate': np.mean(recovery_success['trust_recovered']) if recovery_success['trust_recovered'] else 0.0,
                'mentor_recovery_rate': np.mean(recovery_success['mentor_recovered']) if recovery_success['mentor_recovered'] else 0.0,
                'avg_recovery_time': np.mean([t for t in recovery_success['recovery_time'] if t is not None]) if any(t is not None for t in recovery_success['recovery_time']) else None,
            }
        
        return analysis
    
    def save_results(self, results: Dict, output_path: str):
        """Save hysteresis experiment results"""
        output_dir = Path(output_path).parent
        output_dir.mkdir(exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nResults saved to {output_path}")


def main():
    """Run hysteresis experiments"""
    experiment = HysteresisExperiment()
    
    print("="*60)
    print("HYSTERESIS EXPERIMENTS")
    print("Testing irrecoverability hypothesis")
    print("="*60)
    
    # Run intervention comparison
    results = experiment.run_intervention_comparison(
        seeds=20,
        intervention_types=[
            None,  # Control
            "increase_feed_slots",
            "trust_heavy_algorithm",
            "boost_norms",
            "combined",
        ],
        intervention_strength=1.0,
        max_steps_before_collapse=400,
        recovery_steps=200,
    )
    
    # Analyze recovery
    analysis = experiment.analyze_recovery(results)
    
    # Print summary
    print("\n" + "="*60)
    print("RECOVERY ANALYSIS")
    print("="*60)
    for intervention, stats in analysis.items():
        print(f"\n{intervention or 'NO INTERVENTION'}:")
        print(f"  Norm recovery rate: {stats['norm_recovery_rate']:.2%}")
        print(f"  Trust recovery rate: {stats['trust_recovery_rate']:.2%}")
        print(f"  Mentor recovery rate: {stats['mentor_recovery_rate']:.2%}")
        if stats['avg_recovery_time']:
            print(f"  Avg recovery time: {stats['avg_recovery_time']:.1f} steps")
    
    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    experiment.save_results(results, output_dir / "hysteresis_experiments.json")
    experiment.save_results(analysis, output_dir / "hysteresis_analysis.json")


if __name__ == "__main__":
    main()

