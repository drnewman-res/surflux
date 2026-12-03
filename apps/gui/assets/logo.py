from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

INK = '#9E2B25' # dull hanko ink pigment
INKD = '#1E1E24'

def draw_contour_frame(filename:Path, show:bool=True):
    fig, ax = plt.subplots(figsize=(6.4, 6.4), facecolor='none')
    ax.set_aspect('equal')
    ax.axis('off')

    scaler = 2.5
    border_lw = 12 * scaler
    internal_lw = 6 * scaler
    
    # Square frame container
    stamp_box = Rectangle((-1.2, -1.2), 2.4, 2.4, fill=False,
        edgecolor=INK, linewidth=border_lw, zorder=5)
    ax.add_patch(stamp_box)

    # Limit bounded to stop flush with internal perimeters
    x = np.linspace(-1.2, 1.2, 300)
    offsets = [-0.7, -0.35, 0.0, 0.35, 0.7]

    # Generate progressively morphing geomorphic profiles
    for idx, offset in enumerate(offsets):
        
        if idx == 0:
            frequency = 1.7
            amplitude = 0.16
            skew_factor = 0.22
            phase_shift = 0.95
        else:
            frequency = 1.9 + (idx * 0.25)
            amplitude = 0.23 - (idx * 0.02)
            skew_factor = 0.35 - (idx * 0.18)
            phase_shift = 0.4 + (idx * 0.45)
        
        asymmetric_envelope = np.exp(skew_factor * x)
        y_wave = amplitude * np.sin(frequency * x + phase_shift) * asymmetric_envelope + offset

        ax.plot(x, y_wave, color=INK, linewidth=internal_lw, 
                alpha=1, solid_capstyle='butt', zorder=3)

    #ax.set_xlim(-1.4, 1.4)
    #ax.set_ylim(-1.4, 1.4)
    
    if show:
        plt.show()
    else:
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        plt.savefig(filename.with_suffix('.svg'), format="svg",)
    plt.close()

def draw_sf_array_frame(filename:Path, show:bool=True):
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=40, facecolor='none')
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Scale factor shrinks the inner content area
    sf = 0.85
    border_lw = 60
    
    stamp_box = Rectangle((-1.2, -1.2), 2.4, 2.4, fill=False,
        edgecolor=INK, linewidth=border_lw, zorder=5, antialiased=False)
    ax.add_patch(stamp_box)

    # 'S' elements
    s_top_bar   = Rectangle((-1.05 * sf,  0.60 * sf), 0.85 * sf, 0.45 * sf, facecolor=INK, linewidth=0, antialiased=False)
    s_top_spine = Rectangle((-1.05 * sf,  0.05 * sf), 0.40 * sf, 0.45 * sf, facecolor=INK, linewidth=0, antialiased=False)
    s_bot_spine = Rectangle((-0.60 * sf, -0.5 * sf), 0.40 * sf, 0.45 * sf, facecolor=INK, linewidth=0, antialiased=False)
    s_bot_bar   = Rectangle((-1.05 * sf, -1.05 * sf), 0.85 * sf, 0.45 * sf, facecolor=INK, linewidth=0, antialiased=False)

    ax.add_patch(s_top_bar)
    ax.add_patch(s_top_spine)
    ax.add_patch(s_bot_spine)
    ax.add_patch(s_bot_bar)

    # 'F' elements
    f_stem      = Rectangle((-0.05 * sf, -1.05 * sf), 0.40 * sf, 0.85 * sf, facecolor=INK, linewidth=0, antialiased=False)
    f_prong_top = Rectangle((-0.05 * sf,  0.55 * sf), 1.10 * sf, 0.50 * sf, facecolor=INK, linewidth=0, antialiased=False)
    f_prong_mid = Rectangle((-0.05 * sf,  0.00 * sf), 0.85 * sf, 0.35 * sf, facecolor=INK, linewidth=0, antialiased=False)

    ax.add_patch(f_prong_top)
    ax.add_patch(f_prong_mid)
    ax.add_patch(f_stem)

    # Locked the boundaries to ensure exact 256x256 pixel output
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    
    if show:
        plt.show()
    else:
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        plt.savefig(filename, transparent=True, bbox_inches=None)
    plt.close()

if __name__ == "__main__":
    from enum import Enum
    from typing import Callable
    from dataclasses import dataclass

    class Role(Enum):
        LOGO = 'logo'
        ICON = 'icon'
    
    @dataclass
    class Asset:
        name: str
        func: Callable
        dpath: Path = Path(__file__).parent.resolve()

        def draw_png(self, r:Role, show:bool=False):
            print(f'Drawing {self.name}, ({r.value})')
            fp = self.dpath.joinpath(f'SF_{r.value}.png')
            self.func(fp, show)
    
    concepts = {
        Role.LOGO:Asset(name='Contour Frame', func=draw_contour_frame),
        Role.ICON:Asset(name='Array SF', func=draw_sf_array_frame),
    }

    for r, lc in concepts.items():
        lc.draw_png(r, False)
