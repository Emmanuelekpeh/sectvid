"""
The Dream Workspace for assembling novel ideas from collective memory.
"""
import numpy as np
import random

class DreamWorkspace:
    def __init__(self, capacity=1000, assembly_count=3):
        self.capacity = capacity
        self.fragments = []
        self.votes = [] # Formerly pheromones
        self.assembly_count = assembly_count

    def deposit_fragment(self, kc_pattern):
        """
        Deposits a new experience fragment or reinforces an existing one.
        """
        if len(self.fragments) >= self.capacity:
            # Evict the oldest fragment
            self.fragments.pop(0)
            self.votes.pop(0)
        
        self.fragments.append(kc_pattern)
        self.votes.append(1.0) # Start with a base vote level

    def sample_and_assemble(self):
        """
        Samples multiple fragments, biased by votes, and assembles them
        into a novel dream pattern.
        """
        if len(self.fragments) < self.assembly_count:
            return None

        # Convert votes to probabilities
        total_votes = sum(self.votes)
        if total_votes == 0:
            return None # Avoid division by zero
        probabilities = [v / total_votes for v in self.votes]
        
        # Sample fragment indices
        chosen_indices = np.random.choice(
            len(self.fragments), 
            size=self.assembly_count, 
            p=probabilities,
            replace=False # Sample unique fragments for assembly
        )
        
        # Upvote the chosen fragments
        for idx in chosen_indices:
            self.votes[idx] += 0.1

        # Assemble the dream by averaging the fragments
        chosen_fragments = [self.fragments[i] for i in chosen_indices]
        assembled_dream = np.mean(chosen_fragments, axis=0)
        
        # The result is a non-sparse vector, which is fine.
        # It represents a blend of multiple sparse ideas.
        return assembled_dream
