"""
Agent Policy Strategies
Scripted policies for agents (Phase 1)
Future: LLM wrapper will go here (Phase 3)
"""

import numpy as np
from typing import Dict, Optional
from sim import Agent, Action, Cohort


class Policy:
    """Base policy class"""
    
    def choose_action(self, agent: Agent, context: Optional[Dict] = None) -> Action:
        """Choose action based on agent state and context"""
        raise NotImplementedError


class WeightedRandomPolicy(Policy):
    """Simple weighted random policy based on strategy weights"""
    
    def choose_action(self, agent: Agent, context: Optional[Dict] = None) -> Action:
        """Choose action from strategy weights"""
        actions = list(Action)
        weights = [agent.strategy[action] for action in actions]
        
        # Normalize
        total = sum(weights)
        if total > 0:
            weights = [w / total for w in weights]
        else:
            weights = [1.0 / len(actions)] * len(actions)
        
        return np.random.choice(actions, p=weights)


class AdaptivePolicy(Policy):
    """Policy that adapts based on agent state (runway, stress, recent outcomes)"""
    
    def choose_action(self, agent: Agent, context: Optional[Dict] = None) -> Action:
        """Adapt strategy based on agent's current state"""
        base_weights = agent.strategy.copy()
        
        # Adjust based on runway
        if agent.runway < 20.0:  # Low runway
            # More aggressive/competitive actions
            base_weights[Action.ATTACK] *= 1.5
            base_weights[Action.POST] *= 1.2
            base_weights[Action.REPLY_SUPPORT] *= 0.7
            base_weights[Action.ALLY_BOOST] *= 0.7
        elif agent.runway > 150.0:  # High runway
            # More cooperative actions
            base_weights[Action.REPLY_SUPPORT] *= 1.3
            base_weights[Action.ALLY_BOOST] *= 1.2
            base_weights[Action.ATTACK] *= 0.6
        
        # Adjust based on stress
        if agent.stress > 5.0:  # High stress
            # More withdraw, less engagement
            base_weights[Action.WITHDRAW] *= 1.5
            base_weights[Action.ATTACK] *= 0.8
        elif agent.stress < 1.0:  # Low stress
            # More engagement
            base_weights[Action.POST] *= 1.2
            base_weights[Action.REPLY_SUPPORT] *= 1.1
        
        # Adjust based on recent outcomes
        recent_memories = agent.memory[-5:]
        if recent_memories:
            recent_successes = sum(1 for m in recent_memories if m.get('outcome') == 'success')
            recent_failures = sum(1 for m in recent_memories if m.get('outcome') in ['negative', 'loss'])
            
            if recent_failures > recent_successes:
                # Shift to safer actions
                base_weights[Action.WITHDRAW] *= 1.3
                base_weights[Action.REPLY_SUPPORT] *= 1.1
                base_weights[Action.ATTACK] *= 0.7
            elif recent_successes > recent_failures * 2:
                # Double down on successful actions
                successful_action = recent_memories[-1].get('action')
                if successful_action == 'reply_support':
                    base_weights[Action.REPLY_SUPPORT] *= 1.4
                elif successful_action == 'attack':
                    base_weights[Action.ATTACK] *= 1.3
                elif successful_action == 'post':
                    base_weights[Action.POST] *= 1.3
        
        # Normalize
        actions = list(Action)
        weights = [base_weights[action] for action in actions]
        total = sum(weights)
        if total > 0:
            weights = [w / total for w in weights]
        else:
            weights = [1.0 / len(actions)] * len(actions)
        
        return np.random.choice(actions, p=weights)


class CohortSpecificPolicy(Policy):
    """Policy that behaves differently based on cohort"""
    
    def __init__(self, base_policy: Policy = None):
        self.base_policy = base_policy or WeightedRandomPolicy()
    
    def choose_action(self, agent: Agent, context: Optional[Dict] = None) -> Action:
        """Choose action with cohort-specific adjustments"""
        if agent.cohort == Cohort.A:
            # Abundance cohort: more cooperative, less aggressive
            if np.random.random() < 0.3:  # 30% chance to override with cooperation
                return np.random.choice([Action.REPLY_SUPPORT, Action.ALLY_BOOST], p=[0.6, 0.4])
        else:  # Cohort S
            # Scarcity cohort: more competitive when threatened
            if agent.runway < 30.0 and np.random.random() < 0.4:
                return Action.ATTACK
        
        return self.base_policy.choose_action(agent, context)


# Default policy factory
def get_default_policy(adaptive: bool = False, cohort_specific: bool = True) -> Policy:
    """Factory function to get default policy"""
    if adaptive:
        base = AdaptivePolicy()
    else:
        base = WeightedRandomPolicy()
    
    if cohort_specific:
        return CohortSpecificPolicy(base)
    else:
        return base

