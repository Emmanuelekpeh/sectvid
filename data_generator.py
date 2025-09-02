"""
Data generator for creating enhanced, animated sprite sequences.
"""
import numpy as np
import config
import cv2

class SpriteAnimationGenerator:
    """Generates enhanced animated sequences of a multi-frame sprite character."""
    
    def __init__(self):
        self._create_background()
        self._create_sprite()
        self.movement_patterns = ['linear', 'circular', 'zigzag', 'random_walk', 'jump']

    def _create_background(self):
        """Creates a background with sky, ground, and a sun."""
        self.background = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, config.FRAME_CHANNELS), dtype=np.float32)
        sky_color = [0.5, 0.7, 1.0]  # Light blue
        ground_color = [0.3, 0.6, 0.2]  # Green
        sun_color = [1.0, 0.9, 0.2] # Yellow
        
        ground_level = config.FRAME_HEIGHT // 2 + 5
        self.background[:ground_level, :, :] = sky_color
        self.background[ground_level:, :, :] = ground_color
        
        # Add a sun
        sun_y, sun_x = 5, config.FRAME_WIDTH - 7
        sun_radius = 3
        y_coords, x_coords = np.ogrid[:config.FRAME_HEIGHT, :config.FRAME_WIDTH]
        sun_mask = (x_coords - sun_x)**2 + (y_coords - sun_y)**2 <= sun_radius**2
        self.background[sun_mask] = sun_color

    def _create_sprite(self):
        """Creates a more detailed 4-frame pixel-art sprite."""
        self.sprite_size = (10, 6) # Height, Width

        # Colors
        skin = [0.9, 0.7, 0.5]
        shirt = [0.8, 0.2, 0.2]
        pants = [0.1, 0.3, 0.8]
        eye = [0.1, 0.1, 0.1]
        hat = [0.5, 0.3, 0.1] # Brown hat
        shoes = [0.2, 0.2, 0.2] # Dark shoes
        T = [0.0, 0.0, 0.0] # Transparency

        # Frame 1: Standing
        f1 = [
            [T, T, hat, hat, T, T],
            [T, skin, skin, skin, skin, T],
            [T, skin, eye, skin, eye, T],
            [shirt, shirt, shirt, shirt, shirt, shirt],
            [shirt, shirt, shirt, shirt, shirt, shirt],
            [pants, pants, pants, pants, pants, pants],
            [T, pants, pants, pants, pants, T],
            [T, T, pants, pants, T, T],
            [T, shoes, shoes, T, shoes, shoes],
            [T, T, T, T, T, T]
        ]

        # Frame 2: Walk 1
        f2 = [
            [T, T, hat, hat, T, T],
            [T, skin, skin, skin, skin, T],
            [T, skin, eye, skin, eye, T],
            [shirt, shirt, shirt, shirt, shirt, shirt],
            [shirt, shirt, shirt, shirt, shirt, shirt],
            [T, pants, pants, pants, T, T],
            [T, T, pants, pants, T, T],
            [T, T, shoes, T, pants, T],
            [T, T, T, T, shoes, T],
            [T, T, T, T, T, T]
        ]
        
        # Frame 3: Standing (acts as other side of walk cycle)
        f3 = f1 
        
        # Frame 4: Walk 2
        f4 = [
            [T, T, hat, hat, T, T],
            [T, skin, skin, skin, skin, T],
            [T, skin, eye, skin, eye, T],
            [shirt, shirt, shirt, shirt, shirt, shirt],
            [shirt, shirt, shirt, shirt, shirt, shirt],
            [T, T, pants, pants, pants, T],
            [T, T, pants, pants, T, T],
            [T, pants, T, shoes, T, T],
            [T, shoes, T, T, T, T],
            [T, T, T, T, T, T]
        ]

        self.sprite_frames = [
            np.array(f, dtype=np.float32) for f in [f1, f2, f3, f4]
        ]
        
    def _draw_sprite(self, frame, sprite_img, x, y):
        """Draws the sprite on the frame, respecting transparency."""
        h, w, _ = sprite_img.shape
        x, y = int(x), int(y)
        
        x_start = max(0, x)
        y_start = max(0, y)
        x_end = min(frame.shape[1], x + w)
        y_end = min(frame.shape[0], y + h)

        sprite_x_start = max(0, -x)
        sprite_y_start = max(0, -y)
        sprite_x_end = w - max(0, (x + w) - frame.shape[1])
        sprite_y_end = h - max(0, (y + h) - frame.shape[0])

        if x_end > x_start and y_end > y_start:
            sprite_chunk = sprite_img[sprite_y_start:sprite_y_end, sprite_x_start:sprite_x_end]
            mask = np.any(sprite_chunk > 0, axis=2)
            frame_slice = frame[y_start:y_end, x_start:x_end]
            frame_slice[mask] = sprite_chunk[mask]
    
    def generate_sequence(self, pattern_type=None):
        """Dispatches to the correct sequence generation method."""
        if pattern_type is None:
            pattern_type = np.random.choice(self.movement_patterns)
        
        if pattern_type == 'linear':
            return self._generate_linear_sequence()
        elif pattern_type == 'circular':
            return self._generate_circular_sequence()
        elif pattern_type == 'zigzag':
            return self._generate_zigzag_sequence()
        elif pattern_type == 'random_walk':
            return self._generate_random_walk_sequence()
        elif pattern_type == 'jump':
            return self._generate_jump_sequence()
        
        return self._generate_linear_sequence() # Fallback

    def _get_sequence_array(self):
        return np.zeros((config.SEQUENCE_LENGTH, config.FRAME_HEIGHT, config.FRAME_WIDTH, config.FRAME_CHANNELS), dtype=np.float32)

    def _generate_linear_sequence(self):
        sequence = self._get_sequence_array()
        x = float(np.random.randint(0, config.FRAME_WIDTH - self.sprite_size[1]))
        y = float(config.FRAME_HEIGHT // 2)
        dx = np.random.uniform(1.0, 2.0) * np.random.choice([-1, 1])
        
        for i in range(config.SEQUENCE_LENGTH):
            frame = self.background.copy()
            x += dx
            if x <= 0 or x >= config.FRAME_WIDTH - self.sprite_size[1]:
                dx *= -1
            x = np.clip(x, 0, config.FRAME_WIDTH - self.sprite_size[1])
            self._draw_sprite(frame, self.sprite_frames[i % 4], x, y)
            sequence[i] = frame
        return sequence

    def _generate_zigzag_sequence(self):
        sequence = self._get_sequence_array()
        x = float(np.random.randint(0, config.FRAME_WIDTH - self.sprite_size[1]))
        y = float(config.FRAME_HEIGHT // 2)
        dx = 1.5
        dy = np.random.uniform(1.0, 2.0) * np.random.choice([-1, 1])

        for i in range(config.SEQUENCE_LENGTH):
            frame = self.background.copy()
            x += dx
            y += dy
            if x <= 0 or x >= config.FRAME_WIDTH - self.sprite_size[1]:
                dx *= -1
            if y <= 0 or y >= config.FRAME_HEIGHT - self.sprite_size[0]:
                dy *= -1
            x = np.clip(x, 0, config.FRAME_WIDTH - self.sprite_size[1])
            y = np.clip(y, 0, config.FRAME_HEIGHT - self.sprite_size[0])
            self._draw_sprite(frame, self.sprite_frames[i % 4], x, y)
            sequence[i] = frame
        return sequence
        
    def _generate_circular_sequence(self):
        sequence = self._get_sequence_array()
        center_x = config.FRAME_WIDTH / 2
        center_y = config.FRAME_HEIGHT / 2
        radius = config.FRAME_WIDTH / 4
        
        for i in range(config.SEQUENCE_LENGTH):
            frame = self.background.copy()
            angle = 2 * np.pi * i / config.SEQUENCE_LENGTH
            x = center_x + radius * np.cos(angle)
            y = center_y + radius * np.sin(angle)
            self._draw_sprite(frame, self.sprite_frames[i % 4], x, y)
            sequence[i] = frame
        return sequence

    def _generate_random_walk_sequence(self):
        sequence = self._get_sequence_array()
        x = float(config.FRAME_WIDTH // 2)
        y = float(config.FRAME_HEIGHT // 2)

        for i in range(config.SEQUENCE_LENGTH):
            frame = self.background.copy()
            x += np.random.normal(0, 1.5)
            y += np.random.normal(0, 1.0)
            x = np.clip(x, 0, config.FRAME_WIDTH - self.sprite_size[1])
            y = np.clip(y, 0, config.FRAME_HEIGHT - self.sprite_size[0])
            self._draw_sprite(frame, self.sprite_frames[i % 4], x, y)
            sequence[i] = frame
        return sequence

    def _generate_jump_sequence(self):
        sequence = self._get_sequence_array()
        x = float(np.random.randint(0, config.FRAME_WIDTH // 2))
        y = float(config.FRAME_HEIGHT // 2)
        vx = 2.0
        vy = -4.0 # Initial upward velocity
        gravity = 0.5

        for i in range(config.SEQUENCE_LENGTH):
            frame = self.background.copy()
            x += vx
            y += vy
            vy += gravity # Apply gravity
            
            ground_level = config.FRAME_HEIGHT // 2
            if y > ground_level:
                y = ground_level
                vy = 0 # Stop falling at the ground

            if x <= 0 or x >= config.FRAME_WIDTH - self.sprite_size[1]:
                vx *= -1
                
            self._draw_sprite(frame, self.sprite_frames[i % 4], x, y)
            sequence[i] = frame
        return sequence

    def get_enhanced_modalities(self, frame, sequence_context=None):
        """Generate multi-modal embeddings from a color frame."""
        gray_frame = cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0

        video_embedding = np.mean(frame, axis=2).flatten()
        if not hasattr(self, 'video_projection'):
            self.video_projection = np.random.randn(video_embedding.shape[0], config.VIDEO_DIM)
        video_embedding = video_embedding @ self.video_projection
        
        audio_embedding = self._generate_audio_features(gray_frame, sequence_context)
        text_embedding = self._generate_text_features(frame)
        
        return [video_embedding, audio_embedding, text_embedding]

    def _generate_audio_features(self, gray_frame, sequence_context=None):
        """Generate audio features based on visual motion."""
        motion = 0
        if sequence_context and len(sequence_context) > 1:
            prev_gray = cv2.cvtColor((sequence_context[-2] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
            motion = np.sum(np.abs(gray_frame - prev_gray))
        
        f1 = np.tanh(motion / 100)
        f2 = np.sin(motion / 50)
        
        audio_features = np.random.randn(config.AUDIO_DIM) * 0.1
        audio_features[0] = f1
        audio_features[1] = f2
        return audio_features

    def _generate_text_features(self, frame):
        """Generate text features based on visual content."""
        avg_color = np.mean(frame, axis=(0, 1))
        
        mask = np.sum(np.abs(frame - self.background), axis=2) > 0.1
        coords = np.argwhere(mask)
        y, x = np.mean(coords, axis=0) if len(coords) > 0 else (0, 0)

        text_features = np.zeros(config.TEXT_DIM)
        text_features[0:3] = avg_color
        text_features[3] = x / config.FRAME_WIDTH
        text_features[4] = y / config.FRAME_HEIGHT
        
        return text_features


# Global generator instance
_generator = None

def get_generator():
    """Get the global data generator instance."""
    global _generator
    if _generator is None:
        _generator = SpriteAnimationGenerator()
    return _generator

def generate_moving_shape_sequence(pattern_type=None):
    """Generate an enhanced movement sequence."""
    return get_generator().generate_sequence(pattern_type)

def get_dummy_modalities(frame, sequence_context=None):
    """Get enhanced multi-modal embeddings (backward compatibility)."""
    return get_generator().get_enhanced_modalities(frame, sequence_context)

def get_enhanced_modalities(frame, sequence_context=None):
    """Get enhanced multi-modal embeddings."""
    return get_generator().get_enhanced_modalities(frame, sequence_context)
