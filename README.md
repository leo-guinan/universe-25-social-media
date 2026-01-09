# Universe-25 Social Media Simulation

A deterministic simulation experiment exploring regime transitions in social media ecosystems, inspired by the Universe-25 mouse behavior experiments. This simulation models how density, ranking algorithms, and agent strategies interact to create different behavioral regimes.

## Overview

The simulation models a social media platform with two agent cohorts:
- **Cohort A (Abundance)**: 80 agents with cooperative strategies, slight runway growth
- **Cohort S (Scarcity)**: 120 agents with competitive strategies, runway decay

Agents can perform 6 actions:
- `POST`: Create content
- `REPLY_SUPPORT`: Support another agent's content (boosts norm_strength)
- `ATTACK`: Create conflict/controversy (reduces norm_strength)
- `ALLY_BOOST`: Boost a trusted ally
- `WITHDRAW`: Low engagement, stress reduction
- `PARENT`: Mentor a newcomer or low-status agent (boosts norm_strength, effectiveness scales with norm_strength)

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run a Single Simulation

```python
from sim import Universe25Sim

# Run with default config
sim = Universe25Sim(seed=42)
sim.run(timesteps=300)

# Access metrics
metrics = sim.metrics_history
print(f"Final population: A={metrics[-1].population['A']}, S={metrics[-1].population['S']}")
```

### Run All Experiments

```bash
python experiments.py
```

This will run 50 seeds for each of three regimes (A, B, C) and save results to `results/experiments.json`.

### Analyze Results

Open and run the Jupyter notebook:

```bash
jupyter notebook analysis.ipynb
```

The notebook will automatically run experiments if results don't exist, then generate visualizations for:
- Survival curves by cohort
- Conflict and withdrawal rates
- Trust network connectivity
- Inequality (Gini coefficients)
- "Beautiful Ones" emergence
- Density phase transitions
- Social fabric metrics (norm_strength, legibility)
- Mentor rates and newcomer survival

### Run Hysteresis Experiments

Test the irrecoverability hypothesis:

```bash
python hysteresis_experiments.py
```

This will:
1. Run simulations to collapse conditions
2. Apply various interventions (feed expansion, trust-heavy algorithm, subsidies, etc.)
3. Measure recovery success rates
4. Generate recovery analysis showing which interventions work (or don't)

### Run Phase Diagram Experiments

Map the point-of-no-return regions:

```bash
python phase_diagram_experiments.py
```

This will:
1. Sweep collapse depth × duration parameter space
2. Apply maximal interventions at each point
3. Identify regions where recovery is possible vs impossible
4. Generate phase diagrams showing irreversible regions
5. Track cohort divergence (scarcity vs abundance recovery differences)

## Configuration

Edit `config.yaml` to adjust simulation parameters:

- **Population**: Total agents and cohort distribution
- **Feed capacity**: How many posts get broad distribution (`FEED_SLOTS`)
- **Resource dynamics**: Runway decay/growth rates, rewards
- **Ranking weights**: How posts are ranked (engagement, conflict, trust, novelty)
- **Density threshold**: When to trigger phase change (Universe-25 mechanism)
- **Action parameters**: Costs and rewards for each action type

## Regimes

Three experimental regimes are included:

### Regime A: Attention-Heavy
- High conflict weight in ranking
- Favors controversy and engagement
- Tests how conflict-driven selection affects survival

### Regime B: Trust-Heavy  
- High trust weight in ranking
- Favors cooperative behaviors
- Tests how trust-based selection affects survival

### Regime C: Dynamic Density Shift (Key Universe-25)
- Base ranking weights (balanced)
- **Automatically shifts** to conflict-heavy when density exceeds threshold
- Mimics Universe-25's phase transition mechanism

## Key Metrics Tracked

### Population
- Alive count by cohort
- Exit rates (scarcity vs abundance)

### Behavior
- Action distribution by cohort
- Conflict rate (#ATTACK actions)
- Withdraw rate (#WITHDRAW actions)

### Social Fabric
- Trust graph (edges from support/ally actions)
- Largest component fraction
- Clustering coefficient

### Universe-25 Phenomena
- **"Beautiful Ones"** index: High status + high withdraw + low replies
- Inequality measures (Gini coefficients for runway and status)
- Density-triggered phase transitions

### Social Fabric Metrics (Phase 2)
- **norm_strength** (0-1): Culture's support for cooperation/parenting
  - Increases with PARENT and REPLY_SUPPORT actions
  - Decreases with ATTACK and high WITHDRAW rates
  - Affects parenting effectiveness (multiplier)
- **legibility** (0-1): Trust signal reliability
  - Decreases with density, conflict, and noise
  - Increases with verified trust signals (trust graph edges)
  - Affects feed ranking (trust weight × legibility)
- **mentor_rate**: Fraction of agents performing PARENT actions
- **mentor_rate_A / mentor_rate_S**: Mentor rates by cohort (tracks divergence)
- **newcomer_count**: Number of newcomers (reproduction analog)
- **newcomer_survival_rate**: Fraction surviving threshold timesteps

### Phase 5: Betrayal Memory & Cohort Divergence
- **betrayal_count** (per agent): Number of times agent was betrayed (trust loss > threshold)
- **parent_willingness** (per agent, 0-1): Willingness to mentor, decays with betrayals
- **mean_betrayal_count_A / S**: Average betrayals per agent by cohort
- **mean_parent_willingness_A / S**: Average parent willingness by cohort
- **beautiful_ones_A / S**: High-status withdrawn agents by cohort
- **mentor_divergence**: Difference between cohort mentor rates (measures structural breakdown)
- **willingness_divergence**: Difference between cohort parent willingness (measures permanent scarring)

## File Structure

```
universe25/
├── config.yaml          # Simulation parameters
├── sim.py              # Core simulation engine
├── policies.py         # Agent policy strategies (Phase 1: scripted)
├── experiments.py      # Experiment runner
├── hysteresis_experiments.py  # Collapse → intervention → recovery tests
├── phase_diagram_experiments.py  # Phase diagram: collapse depth × duration
├── analysis.ipynb      # Analysis and visualization notebook
├── requirements.txt    # Python dependencies
└── results/            # Generated results (created on run)
    ├── experiments.json
    ├── *.png           # Generated plots
    └── final_statistics.csv
```

## Phase Roadmap

### Phase 0-1: ✅ Complete
- Minimal viable simulation (no LLMs)
- Data models (Agent, Post, World)
- 5 action types
- Environment mechanics (ranking, resources, stress)
- Density-triggered phase change
- Metrics tracking
- Experiment runner

### Phase 2: ✅ Complete - Social Fabric Layer
- ✅ `PARENT` action (mentoring newcomers)
- ✅ `norm_strength` global variable (0-1)
- ✅ `legibility` global variable (trust signal reliability)
- ✅ Newcomer influx system (reproduction analog)
- ✅ Norm strength affects parenting effectiveness
- ✅ Legibility affects trust ranking weight
- ✅ Irrecoverability protocol (collapse detection)
- ✅ Recovery intervention testing (`hysteresis_experiments.py`)
- ✅ Hysteresis analysis (intervention effectiveness)
- ✅ Split feeds (separate feeds per cohort with cross-leakage)

### Phase 5: ✅ Complete - Memory of Betrayal & Phase Diagrams
- ✅ **Betrayal memory**: Agents track trust violations (betrayals)
- ✅ **Parent willingness decay**: Betrayals reduce willingness to mentor
- ✅ **Agent-level hysteresis**: Some agents never re-engage even after norms recover
- ✅ **Cohort divergence tracking**: Separate metrics for abundance vs scarcity cohorts
- ✅ **Cross-cohort comparison**: Track how scarcity vs abundance diverge in recovery
- ✅ **Phase diagram experiments** (`phase_diagram_experiments.py`): Map collapse depth × duration to recovery regions
- ✅ **Point-of-no-return mapping**: Identify regions where recovery is impossible even with maximal intervention

### Phase 3: Future
- LLM agent policies (optional)
- Replace strategy weights with LLM decisions
- Deterministic environment, LLM-controlled agents

### Phase 4: Extensions
- Topic clustering + faction formation
- Quote-tweets / dogpiles (attack amplification)
- Algorithmic personalization
- Moderation policies
- Shadow-bans

## Understanding the Results

### Survival Curves
Compare how each cohort survives under different ranking regimes. The Universe-25 hypothesis suggests that regime C (dynamic density) should show collapse patterns similar to the mouse experiments.

### Conflict/Withdrawal Rates
Track behavioral shifts. High conflict + high withdrawal may indicate collapse conditions.

### Trust Network
Monitor social fabric health. Fragmentation (multiple small components) suggests breakdown of cooperation.

### Beautiful Ones
High-status agents who withdraw from engagement. In Universe-25, these emerged before total collapse as resources became concentrated.

### Density Phase Transitions
The key mechanism: when post volume / feed slots exceeds threshold, ranking shifts to favor conflict. This creates a feedback loop that may be irreversible (hysteresis).

## Key Findings (Phase 5)

The betrayal memory and phase diagram experiments reveal:

1. **Structural scarring**: Agents with high betrayal counts become permanently unwilling to mentor, even after norms recover
2. **Cohort divergence**: Scarcity cohort shows lower parent willingness and mentor rates than abundance cohort
3. **Point of no return**: Beyond certain collapse depth × duration combinations, recovery becomes impossible even with maximal interventions
4. **Hysteresis**: Once collapsed, systems require much stronger interventions to recover than would have prevented collapse

## References

- Universe-25 mouse behavior experiments (Calhoun, 1968-1972)
- Social media algorithm ranking effects
- Phase transitions in complex systems
- Selection gradient theory
- Memory of betrayal and trust repair in social systems

## License

MIT License - Feel free to experiment and extend.

