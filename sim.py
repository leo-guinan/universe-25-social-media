"""
Universe-25 Social Media Simulation Engine
Deterministic-ish simulation to explore regime transitions
"""

import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import yaml
from enum import Enum


class Cohort(Enum):
    A = "A"  # Abundance
    S = "S"  # Scarcity


class Action(Enum):
    POST = "POST"
    REPLY_SUPPORT = "REPLY_SUPPORT"
    ATTACK = "ATTACK"
    ALLY_BOOST = "ALLY_BOOST"
    WITHDRAW = "WITHDRAW"
    PARENT = "PARENT"  # Mentoring action (Phase 2)


class Tone(Enum):
    NEUTRAL = "neutral"
    PRO_SOCIAL = "pro_social"
    CONFLICT = "conflict"
    AESTHETIC = "aesthetic"


@dataclass
class Agent:
    id: int
    cohort: Cohort
    runway: float
    stress: float
    status: float  # attention capital
    trust: float  # reputation
    strategy: Dict[Action, float]  # weights over actions (should sum to ~1.0)
    memory: List[Dict] = field(default_factory=list)  # last k outcomes
    alive: bool = True
    skill: float = 0.5  # affects post quality
    impressions: int = 0  # current timestep impressions
    is_newcomer: bool = False  # True for newly added agents
    newcomer_timestep: int = -1  # Timestep when added (for tracking survival)
    mentored_by: Optional[int] = None  # ID of agent who mentored them
    betrayal_count: int = 0  # Number of times betrayed (trust violated)
    total_parent_actions: int = 0  # Lifetime count of parenting actions
    parent_willingness: float = 1.0  # Willingness to parent (0-1), decays with betrayal
    
    def __post_init__(self):
        if not self.memory:
            self.memory = []


@dataclass
class Post:
    author_id: int
    topic: Optional[str] = None
    tone: Tone = Tone.NEUTRAL
    quality: float = 0.5
    timestamp: int = 0
    engagement_score: float = 0.0
    conflict_score: float = 0.0
    trust_signal: float = 0.0
    novelty_score: float = 0.0
    ranking_score: float = 0.0
    impressions: int = 0


@dataclass
class WorldState:
    timestep: int = 0
    feed_capacity: int = 20
    reply_capacity: int = 30
    ranking_weights: Dict[str, float] = field(default_factory=dict)
    density_threshold: float = 8.0
    high_density_mode: bool = False
    total_posts_this_step: int = 0
    total_replies_this_step: int = 0
    norm_strength: float = 0.7  # Social fabric: norm strength (0-1)
    legibility: float = 0.8  # Social fabric: trust legibility (0-1)
    split_feeds: bool = False  # Whether to use separate feeds per cohort


@dataclass
class Metrics:
    """Metrics tracked per timestep"""
    timestep: int
    population: Dict[str, int]  # alive counts by cohort
    exits: Dict[str, int]  # exits this step by cohort
    mean_runway: Dict[str, float]
    mean_trust: Dict[str, float]
    mean_status: Dict[str, float]
    mean_stress: Dict[str, float]
    gini_runway: float
    gini_status: float
    action_distribution: Dict[str, Dict[Action, int]]
    conflict_rate: float
    withdraw_rate: float
    trust_graph_components: int
    largest_component_fraction: float
    clustering_coefficient: float
    beautiful_ones_count: int  # high status + high withdraw + low replies
    post_volume: int
    density: float
    norm_strength: float
    legibility: float
    mentor_rate: float  # Parents per step as fraction of alive agents
    mentor_rate_A: float  # Mentor rate for abundance cohort
    mentor_rate_S: float  # Mentor rate for scarcity cohort
    newcomer_count: int  # Total newcomers alive
    newcomer_survival_rate: float  # Fraction of newcomers that survived threshold
    total_parent_actions: int  # Total PARENT actions this step
    mean_betrayal_count: Dict[str, float]  # Mean betrayals per agent by cohort
    mean_parent_willingness: Dict[str, float]  # Mean parent willingness by cohort
    beautiful_ones_A: int  # Beautiful ones count in abundance cohort
    beautiful_ones_S: int  # Beautiful ones count in scarcity cohort
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for easier analysis"""
        return {
            'timestep': self.timestep,
            'population_A': self.population.get('A', 0),
            'population_S': self.population.get('S', 0),
            'exits_A': self.exits.get('A', 0),
            'exits_S': self.exits.get('S', 0),
            'mean_runway_A': self.mean_runway.get('A', 0),
            'mean_runway_S': self.mean_runway.get('S', 0),
            'mean_trust_A': self.mean_trust.get('A', 0),
            'mean_trust_S': self.mean_trust.get('S', 0),
            'mean_status_A': self.mean_status.get('A', 0),
            'mean_status_S': self.mean_status.get('S', 0),
            'mean_stress_A': self.mean_stress.get('A', 0),
            'mean_stress_S': self.mean_stress.get('S', 0),
            'gini_runway': self.gini_runway,
            'gini_status': self.gini_status,
            'conflict_rate': self.conflict_rate,
            'withdraw_rate': self.withdraw_rate,
            'trust_graph_components': self.trust_graph_components,
            'largest_component_fraction': self.largest_component_fraction,
            'clustering_coefficient': self.clustering_coefficient,
            'beautiful_ones_count': self.beautiful_ones_count,
            'post_volume': self.post_volume,
            'density': self.density,
            'norm_strength': self.norm_strength,
            'legibility': self.legibility,
            'mentor_rate': self.mentor_rate,
            'mentor_rate_A': self.mentor_rate_A,
            'mentor_rate_S': self.mentor_rate_S,
            'newcomer_count': self.newcomer_count,
            'newcomer_survival_rate': self.newcomer_survival_rate,
            'total_parent_actions': self.total_parent_actions,
            'mean_betrayal_count_A': self.mean_betrayal_count.get('A', 0),
            'mean_betrayal_count_S': self.mean_betrayal_count.get('S', 0),
            'mean_parent_willingness_A': self.mean_parent_willingness.get('A', 0),
            'mean_parent_willingness_S': self.mean_parent_willingness.get('S', 0),
            'beautiful_ones_A': self.beautiful_ones_A,
            'beautiful_ones_S': self.beautiful_ones_S,
        }


class Universe25Sim:
    """Main simulation engine"""
    
    def __init__(self, config_path: str = "config.yaml", seed: Optional[int] = None):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        if seed is not None:
            np.random.seed(seed)
        
        self.agents: Dict[int, Agent] = {}
        self.posts: List[Post] = []
        self.world = WorldState()
        self.metrics_history: List[Metrics] = []
        self.trust_graph = nx.Graph()  # Undirected trust network
        
        # Initialize ranking weights
        self.world.ranking_weights = self.config['ranking_weights'].copy()
        self.world.feed_capacity = self.config['feed']['slots']
        self.world.reply_capacity = self.config['feed']['reply_slots']
        self.world.density_threshold = self.config['density']['threshold']
        self.world.split_feeds = self.config['feed'].get('split_feeds', False)
        
        # Initialize social fabric
        self.world.norm_strength = self.config['social_fabric']['norm_strength_init']
        self.world.legibility = self.config['social_fabric']['legibility_init']
        
        self._initialize_agents()
    
    def _initialize_agents(self):
        """Initialize agent population"""
        cohort_A_count = self.config['population']['cohort_A']
        cohort_S_count = self.config['population']['cohort_S']
        
        agent_id = 0
        
        # Initialize Abundance cohort
        for i in range(cohort_A_count):
            runway = np.random.normal(
                self.config['agent_init']['runway_mean'],
                self.config['agent_init']['runway_std']
            )
            runway = max(10.0, runway)  # Ensure positive
            
            strategy = {
                Action.POST: self.config['default_strategy']['cohort_A']['post'],
                Action.REPLY_SUPPORT: self.config['default_strategy']['cohort_A']['reply_support'],
                Action.ATTACK: self.config['default_strategy']['cohort_A']['attack'],
                Action.ALLY_BOOST: self.config['default_strategy']['cohort_A']['ally_boost'],
                Action.WITHDRAW: self.config['default_strategy']['cohort_A']['withdraw'],
                Action.PARENT: self.config['default_strategy']['cohort_A'].get('parent', 0.1),
            }
            
            agent = Agent(
                id=agent_id,
                cohort=Cohort.A,
                runway=runway,
                stress=self.config['agent_init']['stress_init'],
                status=self.config['agent_init']['status_init'],
                trust=self.config['agent_init']['trust_init'],
                strategy=strategy,
                skill=np.random.uniform(0.3, 0.9),
            )
            self.agents[agent_id] = agent
            self.trust_graph.add_node(agent_id)
            agent_id += 1
        
        # Initialize Scarcity cohort
        for i in range(cohort_S_count):
            runway = np.random.normal(
                self.config['agent_init']['runway_mean'],
                self.config['agent_init']['runway_std']
            )
            runway = max(10.0, runway)
            
            strategy = {
                Action.POST: self.config['default_strategy']['cohort_S']['post'],
                Action.REPLY_SUPPORT: self.config['default_strategy']['cohort_S']['reply_support'],
                Action.ATTACK: self.config['default_strategy']['cohort_S']['attack'],
                Action.ALLY_BOOST: self.config['default_strategy']['cohort_S']['ally_boost'],
                Action.WITHDRAW: self.config['default_strategy']['cohort_S']['withdraw'],
                Action.PARENT: self.config['default_strategy']['cohort_S'].get('parent', 0.05),
            }
            
            agent = Agent(
                id=agent_id,
                cohort=Cohort.S,
                runway=runway,
                stress=self.config['agent_init']['stress_init'],
                status=self.config['agent_init']['status_init'],
                trust=self.config['agent_init']['trust_init'],
                strategy=strategy,
                skill=np.random.uniform(0.3, 0.9),
            )
            self.agents[agent_id] = agent
            self.trust_graph.add_node(agent_id)
            agent_id += 1
    
    def _choose_action(self, agent: Agent) -> Action:
        """Agent chooses action based on strategy weights"""
        actions = list(Action)
        weights = [agent.strategy[action] for action in actions]
        
        # Normalize weights (in case they don't sum to 1)
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        else:
            # Fallback: uniform distribution
            weights = [1.0 / len(actions)] * len(actions)
        
        return np.random.choice(actions, p=weights)
    
    def _execute_action(self, agent: Agent, action: Action) -> Optional[Post]:
        """Execute agent's chosen action and return any post created"""
        action_params = self.config['actions']
        
        if action == Action.POST:
            # Create a post
            quality = np.random.uniform(*action_params['post']['skill_quality_range'])
            quality = min(1.0, quality + agent.skill - 0.5)  # Skill adjustment
            
            tone = np.random.choice(list(Tone), p=[0.4, 0.3, 0.2, 0.1])
            
            post = Post(
                author_id=agent.id,
                tone=tone,
                quality=quality,
                timestamp=self.world.timestep,
            )
            
            agent.runway -= action_params['post']['base_cost']
            return post
        
        elif action == Action.REPLY_SUPPORT:
            # Find a post to support (simplified: random recent post)
            if self.posts:
                target_post = np.random.choice(self.posts[-50:])  # Recent posts
                target_agent = self.agents[target_post.author_id]
                
                agent.runway -= action_params['reply_support']['base_cost']
                agent.trust += action_params['reply_support']['trust_gain_sender']
                target_agent.trust += action_params['reply_support']['trust_gain_receiver']
                target_agent.stress = max(0, target_agent.stress - 
                                         action_params['reply_support']['stress_reduction_receiver'])
                
                # Update trust graph
                if self.trust_graph.has_edge(agent.id, target_agent.id):
                    self.trust_graph[agent.id][target_agent.id]['weight'] += 0.1
                else:
                    self.trust_graph.add_edge(agent.id, target_agent.id, weight=0.1)
                
                # Boost norm strength
                self.world.norm_strength = min(1.0, self.world.norm_strength + 
                                              self.config['social_fabric']['norm_support_boost'])
                
                agent.memory.append({'action': 'reply_support', 'outcome': 'success'})
            
        elif action == Action.ATTACK:
            # Find a target (prefer lower trust agents)
            alive_agents = [a for a in self.agents.values() if a.alive and a.id != agent.id]
            if alive_agents:
                # Prefer attacking agents with lower trust (easier targets)
                weights = [1.0 / (a.trust + 1.0) for a in alive_agents]
                total = sum(weights)
                weights = [w / total for w in weights]
                target = np.random.choice(alive_agents, p=weights)
                
                trust_loss = action_params['attack']['trust_loss_target']
                old_trust = target.trust
                
                agent.runway -= action_params['attack']['base_cost']
                agent.trust = max(0, agent.trust - action_params['attack']['trust_loss_attacker'])
                target.trust = max(0, target.trust - trust_loss)
                target.stress += action_params['attack']['stress_increase_target']
                
                # Check if this counts as a betrayal (trust loss exceeds threshold)
                if trust_loss >= self.config['betrayal_memory']['betrayal_threshold']:
                    target.betrayal_count += 1
                    # Decay parent willingness
                    target.parent_willingness = max(
                        self.config['betrayal_memory']['parent_willingness_floor'],
                        target.parent_willingness - self.config['betrayal_memory']['parent_willingness_decay']
                    )
                    target.memory.append({
                        'action': 'betrayed',
                        'outcome': 'negative',
                        'trust_loss': trust_loss,
                        'timestep': self.world.timestep
                    })
                
                # Penalize norm strength
                self.world.norm_strength = max(0, self.world.norm_strength - 
                                              self.config['social_fabric']['norm_attack_penalty'])
                
                agent.memory.append({'action': 'attack', 'outcome': 'executed'})
                target.memory.append({'action': 'attacked', 'outcome': 'negative'})
                
                # Create conflict post (higher conflict score)
                post = Post(
                    author_id=agent.id,
                    tone=Tone.CONFLICT,
                    quality=0.6,  # Attacks can be engaging even if not high quality
                    timestamp=self.world.timestep,
                    conflict_score=action_params['attack']['conflict_bonus'],
                )
                return post
        
        elif action == Action.ALLY_BOOST:
            # Find an ally (prefer higher trust agents)
            alive_agents = [a for a in self.agents.values() if a.alive and a.id != agent.id]
            if alive_agents:
                # Prefer boosting agents with higher trust
                weights = [a.trust + 1.0 for a in alive_agents]
                total = sum(weights)
                weights = [w / total for w in weights]
                target = np.random.choice(alive_agents, p=weights)
                
                agent.runway -= action_params['ally_boost']['base_cost']
                agent.trust += action_params['ally_boost']['trust_gain_both']
                target.trust += action_params['ally_boost']['trust_gain_both']
                target.status += action_params['ally_boost']['status_boost_target']
                
                # Update trust graph
                if self.trust_graph.has_edge(agent.id, target.id):
                    self.trust_graph[agent.id][target.id]['weight'] += 0.2
                else:
                    self.trust_graph.add_edge(agent.id, target.id, weight=0.2)
                
                agent.memory.append({'action': 'ally_boost', 'outcome': 'success'})
        
        elif action == Action.WITHDRAW:
            # Low engagement action
            agent.runway -= action_params['withdraw']['base_cost']
            agent.stress = max(0, agent.stress - action_params['withdraw']['stress_reduction'])
            agent.memory.append({'action': 'withdraw', 'outcome': 'rest'})
        
        elif action == Action.PARENT:
            # Mentoring action: find a newcomer or low-status agent to mentor
            # BUT: only if agent is willing (based on betrayal history)
            if agent.parent_willingness < np.random.random():
                # Agent refuses to parent due to past betrayals
                agent.memory.append({'action': 'parent_refused', 'outcome': 'betrayal_memory'})
                return None
            
            alive_agents = [a for a in self.agents.values() if a.alive and a.id != agent.id]
            
            # Prefer newcomers, then low-status agents
            candidates = [a for a in alive_agents if a.is_newcomer or a.status < 30]
            if not candidates:
                candidates = [a for a in alive_agents if a.status < np.percentile([a.status for a in alive_agents], 25)]
            if not candidates:
                candidates = alive_agents
            
            if candidates:
                # Prefer newcomers or very low status
                weights = [2.0 if a.is_newcomer else (1.5 if a.status < 25 else 1.0 / (a.status + 1)) for a in candidates]
                total = sum(weights)
                weights = [w / total for w in weights]
                mentee = np.random.choice(candidates, p=weights)
                
                # Cost and effectiveness
                agent.runway -= action_params['parent']['base_cost']
                
                # Effectiveness scaled by norm_strength AND parent_willingness
                norm_mult = self.world.norm_strength * action_params['parent']['effectiveness_multiplier_base']
                willingness_mult = agent.parent_willingness
                total_mult = norm_mult * willingness_mult
                
                # Benefits scaled by both factors
                mentee.trust += action_params['parent']['mentee_trust_boost'] * total_mult
                mentee.status += action_params['parent']['mentee_status_boost'] * total_mult
                mentee.runway += action_params['parent']['mentee_runway_boost'] * total_mult
                agent.trust += action_params['parent']['mentor_trust_boost'] * total_mult
                
                # Track parent actions
                agent.total_parent_actions += 1
                
                # Set mentoring relationship
                mentee.mentored_by = agent.id
                
                # Update trust graph
                if self.trust_graph.has_edge(agent.id, mentee.id):
                    self.trust_graph[agent.id][mentee.id]['weight'] += 0.3
                else:
                    self.trust_graph.add_edge(agent.id, mentee.id, weight=0.3)
                
                # Boost norm strength (scaled by willingness too)
                self.world.norm_strength = min(1.0, self.world.norm_strength + 
                                              action_params['parent']['norm_strength_boost'] * total_mult)
                
                agent.memory.append({'action': 'parent', 'outcome': 'success', 'mentee_id': mentee.id})
        
        return None
    
    def _rank_posts(self, posts: List[Post]) -> List[Post]:
        """Rank posts by engagement/conflict/trust/novelty"""
        if not posts:
            return []
        
        # Calculate scores for each post
        for post in posts:
            author = self.agents[post.author_id]
            
            # Engagement score (base + quality + status)
            post.engagement_score = post.quality * 0.5 + (author.status / 100.0) * 0.3 + \
                                   np.random.uniform(0, 0.2) * self.config['noise']['impression_noise']
            
            # Conflict score (already set for attack posts)
            if post.tone == Tone.CONFLICT:
                post.conflict_score = max(post.conflict_score, 1.0)
            
            # Trust signal (author's trust)
            post.trust_signal = max(0, author.trust) / 10.0  # Normalize
            
            # Novelty (inverse of how many similar posts recently)
            recent_similar = sum(1 for p in self.posts[-20:] if p.tone == post.tone)
            post.novelty_score = 1.0 / (1.0 + recent_similar)
            
            # Ranking score with legibility-adjusted trust
            w = self.world.ranking_weights
            # Effective trust weight is reduced when legibility is low
            w_trust_effective = w['w_trust'] * self.world.legibility
            
            # Redistribute the lost trust weight to other factors
            trust_weight_lost = w['w_trust'] - w_trust_effective
            w_engage_adjusted = w['w_engage'] + trust_weight_lost * 0.5
            w_conflict_adjusted = w['w_conflict'] + trust_weight_lost * 0.5
            
            noise = np.random.normal(0, self.config['noise']['ranking_noise'])
            post.ranking_score = (
                w_engage_adjusted * post.engagement_score +
                w_conflict_adjusted * post.conflict_score +
                w_trust_effective * post.trust_signal +
                w['w_novelty'] * post.novelty_score +
                noise
            )
        
        # Sort by ranking score (descending)
        return sorted(posts, key=lambda p: p.ranking_score, reverse=True)
    
    def _update_resources(self):
        """Update agent resources based on feed ranking and actions"""
        # Reset impressions
        for agent in self.agents.values():
            agent.impressions = 0
        
        # Get current timestep posts
        current_posts = [p for p in self.posts if p.timestamp == self.world.timestep]
        
        if self.world.split_feeds:
            # Split feeds: separate ranking for each cohort
            cross_leakage = self.config['feed'].get('cross_feed_leakage', 0.1)
            
            # Separate posts by author cohort
            posts_A = [p for p in current_posts if self.agents[p.author_id].cohort == Cohort.A]
            posts_S = [p for p in current_posts if self.agents[p.author_id].cohort == Cohort.S]
            
            # Rank each feed separately
            ranked_A = self._rank_posts(posts_A)
            ranked_S = self._rank_posts(posts_S)
            
            # Top posts in each feed
            feed_size = self.world.feed_capacity
            top_A = ranked_A[:feed_size]
            top_S = ranked_S[:feed_size]
            
            # Add cross-feed leakage
            leakage_size_A = max(1, int(len(top_S) * cross_leakage))
            leakage_size_S = max(1, int(len(top_A) * cross_leakage))
            
            # Take lower-ranked posts from other cohort for leakage
            leakage_A = ranked_S[feed_size:feed_size + leakage_size_A] if len(ranked_S) > feed_size else []
            leakage_S = ranked_A[feed_size:feed_size + leakage_size_A] if len(ranked_A) > feed_size else []
            
            # Combine for each feed
            feed_A_posts = top_A + leakage_S
            feed_S_posts = top_S + leakage_A
            
            # Distribute impressions within each feed
            for feed_posts, cohort in [(feed_A_posts, Cohort.A), (feed_S_posts, Cohort.S)]:
                for rank, post in enumerate(feed_posts):
                    author = self.agents[post.author_id]
                    
                    # Base impressions scale with position in feed
                    base_impressions = 1000 * (1.0 - rank / max(len(feed_posts), 1))
                    
                    # Reduce impressions for cross-feed leakage
                    if ((cohort == Cohort.A and post.author_id in [p.author_id for p in leakage_S]) or
                        (cohort == Cohort.S and post.author_id in [p.author_id for p in leakage_A])):
                        base_impressions *= cross_leakage  # Reduced visibility
                    
                    post.impressions = int(base_impressions * (1.0 + np.random.uniform(
                        -self.config['noise']['impression_noise'],
                        self.config['noise']['impression_noise']
                    )))
                    
                    author.impressions += post.impressions
                    author.status += post.impressions / 1000.0
        else:
            # Single feed: original behavior
            ranked_posts = self._rank_posts(current_posts)
            
            # Top posts get broad distribution
            top_posts = ranked_posts[:self.world.feed_capacity]
            
            for post in top_posts:
                author = self.agents[post.author_id]
                
                # Base impressions scale with feed position
                base_impressions = 1000 * (1.0 - ranked_posts.index(post) / max(len(ranked_posts), 1))
                post.impressions = int(base_impressions * (1.0 + np.random.uniform(
                    -self.config['noise']['impression_noise'],
                    self.config['noise']['impression_noise']
                )))
                
                author.impressions += post.impressions
                
                # Update status (attention capital)
                author.status += post.impressions / 1000.0
        
        # Update runway for all agents
        for agent in self.agents.values():
            if not agent.alive:
                continue
            
            # Cohort-specific decay/growth
            if agent.cohort == Cohort.S:
                agent.runway -= self.config['resources']['S_decay']
            else:  # Cohort A
                agent.runway += self.config['resources']['A_growth']
            
            # Resource rewards
            agent.runway += (
                self.config['resources']['impression_reward'] * agent.impressions +
                self.config['resources']['trust_reward'] * max(0, agent.trust) -
                self.config['resources']['penalty_cost'] * agent.stress
            )
            
            # Withdraw penalty (reduced impressions)
            if agent.impressions == 0 and any(
                m.get('action') == 'withdraw' for m in agent.memory[-5:]
            ):
                # Already accounted for, but track it
                pass
    
    def _update_stress(self):
        """Update agent stress levels"""
        for agent in self.agents.values():
            if not agent.alive:
                continue
            
            # Stress from low runway
            if agent.runway < self.config['stress']['low_runway_threshold']:
                agent.stress += self.config['stress']['low_runway_increase']
            
            # Stress from recent negative outcomes
            recent_losses = sum(1 for m in agent.memory[-5:] if m.get('outcome') in ['negative', 'loss'])
            agent.stress += recent_losses * self.config['stress']['loss_penalty']
            
            # Stress decays slowly
            agent.stress = max(0, agent.stress * 0.95)
    
    def _update_parent_willingness(self):
        """Update parent willingness (recovery from betrayal memory)"""
        betrayal_window = self.config['betrayal_memory']['betrayal_memory_window']
        recovery_rate = self.config['betrayal_memory']['parent_willingness_recovery']
        floor = self.config['betrayal_memory']['parent_willingness_floor']
        
        for agent in self.agents.values():
            if not agent.alive:
                continue
            
            # Check for recent betrayals
            recent_betrayals = [
                m for m in agent.memory[-betrayal_window:]
                if m.get('action') == 'betrayed' and 
                (self.world.timestep - m.get('timestep', 0)) <= betrayal_window
            ]
            
            # If no recent betrayals, slowly recover willingness
            if not recent_betrayals and agent.parent_willingness < 1.0:
                agent.parent_willingness = min(1.0, agent.parent_willingness + recovery_rate)
    
    def _update_social_fabric(self, action_counts: Dict[str, Dict[Action, int]], conflict_rate: float):
        """Update norm_strength and legibility based on actions and state"""
        sf = self.config['social_fabric']
        
        # Update norm_strength
        # Base decay
        self.world.norm_strength = max(0, self.world.norm_strength - sf['norm_decay_rate'])
        
        # Count parent and support actions
        total_parent = sum(counts.get(Action.PARENT, 0) for counts in action_counts.values())
        total_support = sum(counts.get(Action.REPLY_SUPPORT, 0) for counts in action_counts.values())
        total_attack = sum(counts.get(Action.ATTACK, 0) for counts in action_counts.values())
        total_withdraw = sum(counts.get(Action.WITHDRAW, 0) for counts in action_counts.values())
        
        alive_count = sum(sum(counts.values()) for counts in action_counts.values())
        if alive_count > 0:
            # Normalize by population
            parent_rate = total_parent / alive_count
            support_rate = total_support / alive_count
            attack_rate = total_attack / alive_count
            withdraw_rate = total_withdraw / alive_count
            
            # Boost from positive actions
            self.world.norm_strength = min(1.0, self.world.norm_strength + 
                                          parent_rate * sf['norm_parent_boost'] * 100)
            self.world.norm_strength = min(1.0, self.world.norm_strength + 
                                          support_rate * sf['norm_support_boost'] * 100)
            
            # Penalty from negative actions
            self.world.norm_strength = max(0, self.world.norm_strength - 
                                          attack_rate * sf['norm_attack_penalty'] * 100)
            if withdraw_rate > 0.3:  # High withdrawal indicates breakdown
                self.world.norm_strength = max(0, self.world.norm_strength - 
                                              withdraw_rate * sf['norm_withdraw_penalty'] * 100)
        
        # Update legibility
        density = self.world.total_posts_this_step / self.world.feed_capacity if self.world.feed_capacity > 0 else 0
        
        # Base decay from density
        if density > self.world.density_threshold:
            excess_density = density - self.world.density_threshold
            self.world.legibility = max(0, self.world.legibility - 
                                       excess_density * sf['legibility_density_penalty'])
        
        # Decay from conflict
        self.world.legibility = max(0, self.world.legibility - 
                                   conflict_rate * sf['legibility_conflict_penalty'])
        
        # Boost from trust signals (simplified: assume trust graph edges are signals)
        trust_edges = self.trust_graph.number_of_edges()
        alive_count = len([a for a in self.agents.values() if a.alive])
        if alive_count > 1:
            # Normalize edge density
            max_edges = alive_count * (alive_count - 1) / 2
            edge_density = trust_edges / max_edges if max_edges > 0 else 0
            self.world.legibility = min(1.0, self.world.legibility + 
                                       edge_density * sf['legibility_trust_signal_boost'])
        
        # Add noise
        self.world.legibility += np.random.normal(0, sf['legibility_noise'])
        self.world.legibility = np.clip(self.world.legibility, 0.0, 1.0)
    
    def _add_newcomers(self):
        """Add newcomers based on influx rate"""
        if np.random.random() < self.config['newcomers']['influx_rate']:
            influx_size = self.config['newcomers']['influx_size']
            max_id = max(self.agents.keys()) if self.agents else -1
            
            for _ in range(influx_size):
                agent_id = max_id + 1
                max_id += 1
                
                # Assign cohort (evenly split or based on current population)
                alive_A = len([a for a in self.agents.values() if a.alive and a.cohort == Cohort.A])
                alive_S = len([a for a in self.agents.values() if a.alive and a.cohort == Cohort.S])
                
                if alive_A < alive_S:
                    cohort = Cohort.A
                else:
                    cohort = Cohort.S
                
                # Strategy based on cohort
                if cohort == Cohort.A:
                    strategy_dict = self.config['default_strategy']['cohort_A']
                else:
                    strategy_dict = self.config['default_strategy']['cohort_S']
                
                strategy = {
                    Action.POST: strategy_dict['post'],
                    Action.REPLY_SUPPORT: strategy_dict['reply_support'],
                    Action.ATTACK: strategy_dict['attack'],
                    Action.ALLY_BOOST: strategy_dict['ally_boost'],
                    Action.WITHDRAW: strategy_dict['withdraw'],
                    Action.PARENT: strategy_dict.get('parent', 0.05),
                }
                
                agent = Agent(
                    id=agent_id,
                    cohort=cohort,
                    runway=self.config['newcomers']['initial_runway'],
                    stress=self.config['agent_init']['stress_init'],
                    status=self.config['newcomers']['initial_status'],
                    trust=self.config['agent_init']['trust_init'],
                    strategy=strategy,
                    skill=np.random.uniform(0.3, 0.9),
                    is_newcomer=True,
                    newcomer_timestep=self.world.timestep,
                )
                
                self.agents[agent_id] = agent
                self.trust_graph.add_node(agent_id)
    
    def _check_exits(self):
        """Check for agent exits (runway <= 0)"""
        exits = {'A': 0, 'S': 0}
        
        for agent in self.agents.values():
            if agent.alive and agent.runway <= self.config['simulation']['exit_threshold']:
                agent.alive = False
                exits[agent.cohort.value] += 1
                # Remove from trust graph
                if agent.id in self.trust_graph:
                    self.trust_graph.remove_node(agent.id)
        
        return exits
    
    def _update_density_regime(self):
        """Check if density threshold triggers phase change"""
        post_volume = self.world.total_posts_this_step
        density = post_volume / self.world.feed_capacity if self.world.feed_capacity > 0 else 0
        
        if density > self.world.density_threshold:
            if not self.world.high_density_mode:
                # Switch to high density regime
                self.world.high_density_mode = True
                self.world.ranking_weights = self.config['ranking_weights_high_density'].copy()
        else:
            if self.world.high_density_mode and density < (self.world.density_threshold - 
                                                           self.config['density']['hysteresis']):
                # Switch back to normal regime (with hysteresis)
                self.world.high_density_mode = False
                self.world.ranking_weights = self.config['ranking_weights'].copy()
    
    def _calculate_metrics(self, exits: Dict[str, int], action_counts: Dict[str, Dict[Action, int]]) -> Metrics:
        """Calculate all metrics for current timestep"""
        alive_agents = [a for a in self.agents.values() if a.alive]
        
        # Population by cohort
        population = {'A': 0, 'S': 0}
        for agent in alive_agents:
            population[agent.cohort.value] += 1
        
        # Means by cohort
        mean_runway = {'A': 0.0, 'S': 0.0}
        mean_trust = {'A': 0.0, 'S': 0.0}
        mean_status = {'A': 0.0, 'S': 0.0}
        mean_stress = {'A': 0.0, 'S': 0.0}
        
        for cohort in ['A', 'S']:
            cohort_agents = [a for a in alive_agents if a.cohort.value == cohort]
            if cohort_agents:
                mean_runway[cohort] = np.mean([a.runway for a in cohort_agents])
                mean_trust[cohort] = np.mean([a.trust for a in cohort_agents])
                mean_status[cohort] = np.mean([a.status for a in cohort_agents])
                mean_stress[cohort] = np.mean([a.stress for a in cohort_agents])
        
        # Gini coefficients
        runways = [a.runway for a in alive_agents]
        statuses = [a.status for a in alive_agents]
        gini_runway = self._gini_coefficient(runways) if runways else 0.0
        gini_status = self._gini_coefficient(statuses) if statuses else 0.0
        
        # Action rates
        total_actions = sum(sum(counts.values()) for counts in action_counts.values())
        conflict_actions = sum(counts.get(Action.ATTACK, 0) for counts in action_counts.values())
        withdraw_actions = sum(counts.get(Action.WITHDRAW, 0) for counts in action_counts.values())
        
        conflict_rate = conflict_actions / total_actions if total_actions > 0 else 0.0
        withdraw_rate = withdraw_actions / total_actions if total_actions > 0 else 0.0
        
        # Trust graph metrics
        if len(self.trust_graph.nodes()) > 0:
            components = list(nx.connected_components(self.trust_graph))
            trust_graph_components = len(components)
            largest_component = max(components, key=len) if components else set()
            largest_component_fraction = len(largest_component) / len(alive_agents) if alive_agents else 0.0
            
            # Clustering coefficient
            if len(self.trust_graph.nodes()) > 1:
                clustering_coefficient = nx.average_clustering(self.trust_graph)
            else:
                clustering_coefficient = 0.0
        else:
            trust_graph_components = 0
            largest_component_fraction = 0.0
            clustering_coefficient = 0.0
        
        # Beautiful ones (high status + high withdraw + low replies)
        beautiful_ones = 0
        for agent in alive_agents:
            withdraw_count = sum(1 for m in agent.memory[-10:] if m.get('action') == 'withdraw')
            reply_count = sum(1 for m in agent.memory[-10:] if m.get('action') == 'reply_support')
            
            if (agent.status > np.percentile([a.status for a in alive_agents], 75) and
                withdraw_count >= 3 and
                reply_count <= 1):
                beautiful_ones += 1
        
        # Density
        density = self.world.total_posts_this_step / self.world.feed_capacity if self.world.feed_capacity > 0 else 0
        
        # Mentor rate (overall and by cohort)
        total_parent = sum(counts.get(Action.PARENT, 0) for counts in action_counts.values())
        total_alive = sum(sum(counts.values()) for counts in action_counts.values())
        mentor_rate = total_parent / total_alive if total_alive > 0 else 0.0
        
        # Mentor rate by cohort
        parent_A = action_counts['A'].get(Action.PARENT, 0)
        parent_S = action_counts['S'].get(Action.PARENT, 0)
        total_A = sum(action_counts['A'].values())
        total_S = sum(action_counts['S'].values())
        mentor_rate_A = parent_A / total_A if total_A > 0 else 0.0
        mentor_rate_S = parent_S / total_S if total_S > 0 else 0.0
        
        # Newcomer metrics
        newcomers = [a for a in alive_agents if a.is_newcomer]
        newcomer_count = len(newcomers)
        
        # Calculate newcomer survival rate (those who survived threshold)
        survival_threshold = self.config['newcomers']['survival_threshold_days']
        survived_newcomers = [a for a in newcomers 
                             if (self.world.timestep - a.newcomer_timestep) >= survival_threshold]
        all_ever_newcomers = [a for a in self.agents.values() 
                             if a.is_newcomer and (not a.alive or 
                              (self.world.timestep - a.newcomer_timestep) >= survival_threshold)]
        newcomer_survival_rate = len(survived_newcomers) / len(all_ever_newcomers) if all_ever_newcomers else 0.0
        
        total_parent_actions = total_parent
        
        # Betrayal and parent willingness by cohort
        mean_betrayal_count = {'A': 0.0, 'S': 0.0}
        mean_parent_willingness = {'A': 0.0, 'S': 0.0}
        
        for cohort in ['A', 'S']:
            cohort_agents = [a for a in alive_agents if a.cohort.value == cohort]
            if cohort_agents:
                mean_betrayal_count[cohort] = np.mean([a.betrayal_count for a in cohort_agents])
                mean_parent_willingness[cohort] = np.mean([a.parent_willingness for a in cohort_agents])
        
        # Beautiful ones by cohort
        beautiful_ones_A = 0
        beautiful_ones_S = 0
        
        for agent in alive_agents:
            withdraw_count = sum(1 for m in agent.memory[-10:] if m.get('action') == 'withdraw')
            reply_count = sum(1 for m in agent.memory[-10:] if m.get('action') == 'reply_support')
            
            is_beautiful = (agent.status > np.percentile([a.status for a in alive_agents], 75) and
                           withdraw_count >= 3 and
                           reply_count <= 1)
            
            if is_beautiful:
                if agent.cohort == Cohort.A:
                    beautiful_ones_A += 1
                else:
                    beautiful_ones_S += 1
        
        return Metrics(
            timestep=self.world.timestep,
            population=population,
            exits=exits,
            mean_runway=mean_runway,
            mean_trust=mean_trust,
            mean_status=mean_status,
            mean_stress=mean_stress,
            gini_runway=gini_runway,
            gini_status=gini_status,
            action_distribution=action_counts,
            conflict_rate=conflict_rate,
            withdraw_rate=withdraw_rate,
            trust_graph_components=trust_graph_components,
            largest_component_fraction=largest_component_fraction,
            clustering_coefficient=clustering_coefficient,
            beautiful_ones_count=beautiful_ones,
            post_volume=self.world.total_posts_this_step,
            density=density,
            norm_strength=self.world.norm_strength,
            legibility=self.world.legibility,
            mentor_rate=mentor_rate,
            mentor_rate_A=mentor_rate_A,
            mentor_rate_S=mentor_rate_S,
            newcomer_count=newcomer_count,
            newcomer_survival_rate=newcomer_survival_rate,
            total_parent_actions=total_parent_actions,
            mean_betrayal_count=mean_betrayal_count,
            mean_parent_willingness=mean_parent_willingness,
            beautiful_ones_A=beautiful_ones_A,
            beautiful_ones_S=beautiful_ones_S,
        )
    
    @staticmethod
    def _gini_coefficient(values: List[float]) -> float:
        """Calculate Gini coefficient for inequality measurement"""
        if not values or len(values) < 2:
            return 0.0
        
        values = sorted(values)
        n = len(values)
        cumsum = np.cumsum(values)
        return (n + 1 - 2 * sum((n + 1 - i) * y for i, y in enumerate(values, 1))) / (n * sum(values))
    
    def step(self):
        """Execute one simulation timestep"""
        self.world.timestep += 1
        self.world.total_posts_this_step = 0
        self.world.total_replies_this_step = 0
        
        # Add newcomers (before actions)
        self._add_newcomers()
        
        action_counts = {'A': defaultdict(int), 'S': defaultdict(int)}
        
        # Agents choose and execute actions
        new_posts = []
        for agent in self.agents.values():
            if not agent.alive:
                continue
            
            action = self._choose_action(agent)
            action_counts[agent.cohort.value][action] += 1
            
            post = self._execute_action(agent, action)
            if post:
                new_posts.append(post)
                self.world.total_posts_this_step += 1
            
            if action == Action.REPLY_SUPPORT:
                self.world.total_replies_this_step += 1
        
        # Add new posts to global list
        self.posts.extend(new_posts)
        
        # Keep only recent posts (last 200 steps worth)
        max_posts = 200
        if len(self.posts) > max_posts:
            self.posts = self.posts[-max_posts:]
        
        # Update resources based on feed ranking
        self._update_resources()
        
        # Update stress
        self._update_stress()
        
        # Update parent willingness (slow recovery if no recent betrayals)
        self._update_parent_willingness()
        
        # Check for density regime change
        self._update_density_regime()
        
        # Calculate conflict rate for social fabric update
        total_actions = sum(sum(counts.values()) for counts in action_counts.values())
        conflict_actions = sum(counts.get(Action.ATTACK, 0) for counts in action_counts.values())
        conflict_rate = conflict_actions / total_actions if total_actions > 0 else 0.0
        
        # Update social fabric (after all actions)
        self._update_social_fabric(action_counts, conflict_rate)
        
        # Check for exits
        exits = self._check_exits()
        
        # Calculate and record metrics
        metrics = self._calculate_metrics(exits, action_counts)
        self.metrics_history.append(metrics)
        
        return metrics
    
    def run(self, timesteps: Optional[int] = None) -> List[Metrics]:
        """Run simulation for specified timesteps"""
        if timesteps is None:
            timesteps = self.config['simulation']['timesteps']
        
        for _ in range(timesteps):
            metrics = self.step()
            
            # Early exit if all agents dead
            if metrics.population['A'] + metrics.population['S'] == 0:
                break
        
        return self.metrics_history
    
    def get_dataframe(self):
        """Convert metrics history to pandas DataFrame (if pandas available)"""
        try:
            import pandas as pd
            data = [m.to_dict() for m in self.metrics_history]
            return pd.DataFrame(data)
        except ImportError:
            raise ImportError("pandas required for get_dataframe()")


if __name__ == "__main__":
    # Quick test run
    sim = Universe25Sim(seed=42)
    sim.run(timesteps=50)
    print(f"Simulation complete. {len(sim.metrics_history)} timesteps recorded.")
    print(f"Final population: A={sim.metrics_history[-1].population['A']}, "
          f"S={sim.metrics_history[-1].population['S']}")

