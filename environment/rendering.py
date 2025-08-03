import pygame
import numpy as np
from pathlib import Path

class WombGuardRenderer:
    def __init__(self, env):
        self.env = env
        self.assets_path = Path(__file__).parent.parent / "assets"
        self._init_pygame()
        self._load_assets()
        
        # Colors
        self.colors = {
            'background': (249, 249, 249),
            'grid': (220, 220, 220),
            'agent': (30, 144, 255),
            'kit': (50, 205, 50),
            'patient': (220, 20, 60),
            'walls': (105, 105, 105),
            'status_panel': (240, 248, 255),
            'text': (0, 0, 0)
        }

    def _init_pygame(self):
        pygame.init()
        pygame.font.init()
        self.window = pygame.display.set_mode(self.env.window_size)
        pygame.display.set_caption("WombGuard Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 16)
        self.title_font = pygame.font.SysFont('Arial', 20, bold=True)

    def _load_assets(self):
        self.icons = {
            'agent': None,
            'kit': None,
            'patient': None,
            'wall': None
        }
        try:
            for name in self.icons.keys():
                path = self.assets_path / "icons" / f"{name}.png"
                if path.exists():
                    img = pygame.image.load(str(path)).convert_alpha()
                    scale = 0.6 if name != 'wall' else 1.0
                    size = int(self.env.cell_size * scale)
                    self.icons[name] = pygame.transform.scale(img, (size, size))
        except Exception as e:
            print(f"Asset loading error: {e}")

    def render(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None
        
        self._draw_background()
        self._draw_grid()
        self._draw_objects()
        self._draw_status_panel()
        pygame.display.flip()
        self.clock.tick(self.env.metadata["render_fps"])
        
        if self.env.render_mode == "rgb_array":
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.window)), (1, 0, 2))
        return True

    def _draw_background(self):
        self.window.fill(self.colors['background'])

    def _draw_grid(self):
        for x in range(self.env.grid_size + 1):
            pygame.draw.line(self.window, self.colors['grid'],
                            (x*self.env.cell_size, 0),
                            (x*self.env.cell_size, self.env.grid_size*self.env.cell_size), 1)
        for y in range(self.env.grid_size + 1):
            pygame.draw.line(self.window, self.colors['grid'],
                            (0, y*self.env.cell_size),
                            (self.env.grid_size*self.env.cell_size, y*self.env.cell_size), 1)

    def _draw_objects(self):
        # Draw walls
        for wall in self.env.walls:
            rect = pygame.Rect(wall[0]*self.env.cell_size, wall[1]*self.env.cell_size,
                             self.env.cell_size, self.env.cell_size)
            if self.icons['wall']:
                self.window.blit(self.icons['wall'], rect)
            else:
                pygame.draw.rect(self.window, self.colors['walls'], rect)
        
        # Draw kit
        kit_rect = pygame.Rect(self.env.kit_pos[0]*self.env.cell_size, 
                             self.env.kit_pos[1]*self.env.cell_size,
                             self.env.cell_size, self.env.cell_size)
        if self.icons['kit']:
            self.window.blit(self.icons['kit'], kit_rect)
        else:
            pygame.draw.rect(self.window, self.colors['kit'], kit_rect)
        
        # Draw patient
        patient_rect = pygame.Rect(self.env.patient_pos[0]*self.env.cell_size,
                                 self.env.patient_pos[1]*self.env.cell_size,
                                 self.env.cell_size, self.env.cell_size)
        if self.icons['patient']:
            self.window.blit(self.icons['patient'], patient_rect)
        else:
            pygame.draw.rect(self.window, self.colors['patient'], patient_rect)
        
        # Draw agent
        center = (int((self.env.agent_pos[0]+0.5)*self.env.cell_size),
                 int((self.env.agent_pos[1]+0.5)*self.env.cell_size))
        if self.icons['agent']:
            self.window.blit(self.icons['agent'], 
                           (center[0]-self.icons['agent'].get_width()//2,
                            center[1]-self.icons['agent'].get_height()//2))
        else:
            pygame.draw.circle(self.window, self.colors['agent'], center, int(self.env.cell_size*0.3))

    def _draw_status_panel(self):
        panel_rect = pygame.Rect(self.env.grid_size*self.env.cell_size, 0, 250, self.env.window_size[1])
        pygame.draw.rect(self.window, self.colors['status_panel'], panel_rect)
        
        status = [
            f"Step: {self.env.current_step}",
            f"Total Reward: {self.env.total_reward:.1f}",
            f"Has Kit: {'Yes' if self.env.has_kit else 'No'}",
            f"At Patient: {'Yes' if np.array_equal(self.env.agent_pos, self.env.patient_pos) else 'No'}",
            f"Deliveries: {self.env.successful_deliveries}"
        ]
        
        y = 20
        for i, line in enumerate(status):
            text = self.title_font.render(line, True, self.colors['text']) if i == 0 else \
                   self.font.render(line, True, self.colors['text'])
            self.window.blit(text, (self.env.grid_size*self.env.cell_size + 20, y))
            y += 30 if i == 0 else 25

    def close(self):
        pygame.display.quit()
        pygame.quit()
