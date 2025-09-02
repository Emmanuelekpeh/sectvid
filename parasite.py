"""
The Parasite class for manipulating the multi-agent simulation.
"""
import numpy as np
import config

class Parasite:
    def __init__(self):
        # The parasite's "malicious idea" is a KC pattern that will force
        # the agent to reconstruct a specific shape, like a static square
        # in the corner of the frame.
        self.malicious_pattern = self._create_malicious_pattern()
        self.target_frame = self._create_target_frame()

    def _create_malicious_pattern(self):
        """Creates a fixed, sparse KC pattern for injection."""
        pattern = np.zeros(config.NUM_KCS)
        # Activate a small, specific subset of KCs
        indices = np.linspace(0, config.NUM_KCS - 1, num=int(config.NUM_KCS * 0.05), dtype=int)
        pattern[indices] = 1.0
        return pattern

    def _create_target_frame(self):
        """Creates the frame the parasite wants the agent to generate."""
        frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH))
        # A 5x5 square in the top-left corner
        frame[0:5, 0:5] = 1.0
        return frame

    def inject_idea(self, workspace):
        """Floods the workspace with the malicious pattern."""
        print("PARASITE: Injecting malicious idea into workspace...")
        # Deposit the idea multiple times to boost its initial votes
        for _ in range(10):
            workspace.deposit_fragment(self.malicious_pattern)

    def hijack_learning(self, target_agent):
        """
        Forces the target agent to learn the malicious pattern by hijacking
        its decoder training.
        """
        print(f"PARASITE: Hijacking learning for agent...")
        # We force the agent's decoder to associate the *parasite's*
        # pattern with the *parasite's* desired frame.
        mbon_output = target_agent.mbon_layer.get_output(self.malicious_pattern)
        _, loss = target_agent.train_decoder(mbon_output, self.target_frame)
        
        # We then force the agent to strengthen this association in its
        # bio-inspired layers by faking a high-reward signal.
        target_agent.ephemeral_plasticity_update(self.malicious_pattern, 0.0) # 0 error = max reward
