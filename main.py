"""
Main entry point for the AI Mushroom Body Video Generator.
"""
import numpy as np
import os
import sys
import config
from brain import Brain
from data_generator import generate_moving_shape_sequence, get_dummy_modalities
from visualization import RealtimeVisualizer, DualAgentVisualizer
from workspace import DreamWorkspace
from parasite import Parasite
from logger import setup_logging, PerformanceMonitor

def main(force_fresh=False):
    """
    Main training and visualization loop for the multi-agent simulation.
    """
    # Setup enhanced logging
    logger = setup_logging(log_level="INFO", log_dir="logs")
    monitor = PerformanceMonitor(logger)
    
    logger.info("Starting AI Mushroom Body Video Generator training...")
    logger.info(f"Configuration: {config.EPOCHS} epochs, {config.SEQUENCE_LENGTH} frames per sequence")
    
    # The shared workspace for all agents
    workspace = DreamWorkspace(capacity=config.REPLAY_BUFFER_SIZE)

    # The external manipulator
    parasite = Parasite()

    # Create our agents (Brains)
    num_agents = 2
    agents = [Brain(workspace=workspace) for _ in range(num_agents)]
    hero_agent = agents[0]
    target_agent = agents[1] # This agent will be attacked by the parasite

    logger.info(f"Initialized {num_agents} agents with workspace capacity {config.REPLAY_BUFFER_SIZE}")
    
    # Check for existing checkpoints and resume if available
    start_epoch = 0
    best_checkpoint = os.path.join(config.CHECKPOINT_DIR, 'best_model.pt')
    latest_checkpoint = None
    
    # Find the latest checkpoint
    if os.path.exists(config.CHECKPOINT_DIR):
        checkpoint_files = [f for f in os.listdir(config.CHECKPOINT_DIR) if f.startswith('checkpoint_epoch_')]
        if checkpoint_files:
            # Extract epoch numbers and find the latest
            epochs = [int(f.split('_')[-1].split('.')[0]) for f in checkpoint_files]
            latest_epoch = max(epochs)
            latest_checkpoint = os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch_{latest_epoch}.pt')
    
    # Resume from checkpoint if available (unless forced to start fresh)
    if not force_fresh and latest_checkpoint and os.path.exists(latest_checkpoint):
        logger.info(f"Found latest checkpoint: {latest_checkpoint}")
        if hero_agent.load_checkpoint(latest_checkpoint):
            if target_agent.load_checkpoint(latest_checkpoint):
                start_epoch = hero_agent.epoch_count + 1
                logger.info(f"Resuming training from epoch {start_epoch}")
            else:
                logger.warning("Failed to load target agent checkpoint, starting fresh")
        else:
            logger.warning("Failed to load hero agent checkpoint, starting fresh")
    elif not force_fresh and os.path.exists(best_checkpoint):
        logger.info(f"No latest checkpoint found, trying best model: {best_checkpoint}")
        if hero_agent.load_checkpoint(best_checkpoint):
            if target_agent.load_checkpoint(best_checkpoint):
                start_epoch = hero_agent.epoch_count + 1
                logger.info(f"Resuming from best model at epoch {start_epoch}")
            else:
                logger.warning("Failed to load target agent from best model, starting fresh")
        else:
            logger.warning("Failed to load hero agent from best model, starting fresh")
    else:
        if force_fresh:
            logger.info("Forced fresh start - ignoring existing checkpoints")
        else:
            logger.info("No checkpoints found, starting fresh training")

    # Setup dual agent visualization (both agents in one window)
    dual_visualizer = DualAgentVisualizer()
    
    logger.info("Dual agent visualization window initialized")

    for epoch in range(start_epoch, config.EPOCHS):
        print(f"Epoch {epoch+1}/{config.EPOCHS}")
        
        # Each agent gets its own experience sequence for the epoch
        agent_sequences = [generate_moving_shape_sequence() for _ in range(num_agents)]
        
        total_epoch_error = 0
        
        for frame_idx in range(config.SEQUENCE_LENGTH):
            for agent_idx, agent in enumerate(agents):
                original_frame = agent_sequences[agent_idx][frame_idx]
                
                # 1. Get latent vector from the agent's brain
                inputs = get_dummy_modalities(original_frame)
                mbon_output, kc_output = agent.forward(inputs)
                
                # 2. Train the agent's decoder
                reconstructed_frame, loss = agent.train_decoder(mbon_output, original_frame)
                
                # 3. Update the agent's bio-inspired layers
                agent.ephemeral_plasticity_update(kc_output, loss)

                # We'll track the hero agent's error for logging
                if agent is hero_agent:
                    total_epoch_error += loss

            # Update dual agent visualization
            if (epoch * config.SEQUENCE_LENGTH + frame_idx) % config.VISUALIZATION_INTERVAL == 0:
                # Prepare Hero Agent data
                hero_inputs = get_dummy_modalities(agent_sequences[0][frame_idx])
                hero_mbon, hero_kc = hero_agent.forward(hero_inputs)
                hero_recon, _ = hero_agent.train_decoder(hero_mbon, agent_sequences[0][frame_idx])
                
                # Extract decoder weights from enhanced decoder structure
                try:
                    # Shape: (in_channels, out_channels, H, W) -> (32, 3, 3, 3)
                    hero_weights_raw = hero_agent.decoder.final_conv.weight.data.numpy()
                    # We want to visualize the filters for one output channel, e.g., Red.
                    # Reshape to (out_channels, in_channels, H, W) and pick the first channel.
                    hero_weights = hero_weights_raw.transpose(1, 0, 2, 3)
                except:
                    hero_weights = np.random.randn(3, 32, 3, 3)
                
                hero_weight_stats = hero_agent.get_weight_summary()
                hero_data = (agent_sequences[0][frame_idx], hero_recon, hero_kc, 
                           hero_agent.mbon_layer.weights, hero_weights, hero_weight_stats)
                
                # Prepare Target Agent data
                target_inputs = get_dummy_modalities(agent_sequences[1][frame_idx])
                target_mbon, target_kc = target_agent.forward(target_inputs)
                target_recon, _ = target_agent.train_decoder(target_mbon, agent_sequences[1][frame_idx])
                
                try:
                    target_weights_raw = target_agent.decoder.final_conv.weight.data.numpy()
                    target_weights = target_weights_raw.transpose(1, 0, 2, 3)
                except:
                    target_weights = np.random.randn(3, 32, 3, 3)
                
                target_weight_stats = target_agent.get_weight_summary()
                target_data = (agent_sequences[1][frame_idx], target_recon, target_kc, 
                             target_agent.mbon_layer.weights, target_weights, target_weight_stats)
                
                # Update both agents in single visualization
                dual_visualizer.update_both(hero_data, target_data)
        
        # Agents dream and are subject to plasticity
        for agent in agents:
            if epoch % config.REPLAY_INTERVAL == 0:
                agent.dream()
            if epoch % config.STRUCTURAL_PLASTICITY_INTERVAL == 0:
                agent.structural_plasticity_update()

        # Parasite acts periodically
        if epoch > 0 and epoch % 20 == 0:
            parasite.inject_idea(workspace)
            parasite.hijack_learning(target_agent)

        avg_epoch_error = total_epoch_error / config.SEQUENCE_LENGTH
        
        # Update epoch tracking and perform weight management
        hero_agent.update_epoch(epoch, avg_epoch_error)
        target_agent.update_epoch(epoch, avg_epoch_error)
        
        # Enhanced logging and monitoring
        hero_stats = hero_agent.get_weight_summary()
        
        # Log training progress
        monitor.log_training_progress(
            epoch=epoch+1, 
            total_epochs=config.EPOCHS, 
            loss=avg_epoch_error
        )
        
        # Log detailed metrics
        logger.log_metrics(
            epoch=epoch+1,
            metrics={
                'hero_loss': avg_epoch_error,
                'kc_sparsity': hero_stats['kc']['sparsity'],
                'mbon_sparsity': hero_stats['mbon']['sparsity'],
                'regularization_loss': hero_stats['regularization_loss'],
                'best_loss': hero_agent.best_loss
            },
            category="training"
        )
        
        # Console output (reduced verbosity)
        print(f"Epoch {epoch+1}: Loss={avg_epoch_error:.4f}, KC_Sparsity={hero_stats['kc']['sparsity']:.3f}")
        
        # Detailed logging every 10 epochs
        if epoch > 0 and epoch % 10 == 0:
            logger.info(f"Detailed stats - Best Loss: {hero_agent.best_loss:.4f}")
            logger.info(f"Weight Stats - KC: mean={hero_stats['kc']['mean']:.3f}, std={hero_stats['kc']['std']:.3f}")
            logger.info(f"Weight Stats - MBON: mean={hero_stats['mbon']['mean']:.3f}, std={hero_stats['mbon']['std']:.3f}")
            
            # Log GPU usage if available
            monitor.log_gpu_usage()
    
    logger.info("Training completed successfully!")

if __name__ == "__main__":
    # Check for command line arguments
    force_fresh = "--fresh" in sys.argv or "--restart" in sys.argv
    main(force_fresh=force_fresh)
