"""Animated DNA double-helix SVG/CSS component for neuro.gen branding and hero displays."""

from __future__ import annotations

import math
import streamlit as st


def get_dna_helix_html(height: int = 240, compact: bool = False, reduced_motion: bool = False) -> str:
    """Generate an original animated DNA double-helix SVG with CSS phase oscillation."""
    rungs = 8 if compact else 13
    width = 160 if compact else 260
    cx = width / 2
    amp = 38 if compact else 64
    top_pad = 16
    step_y = (height - 2 * top_pad) / max(rungs - 1, 1)

    svg_elements: list[str] = []
    pts_a: list[tuple[float, float]] = []
    pts_b: list[tuple[float, float]] = []

    for i in range(rungs):
        y = top_pad + i * step_y
        phase = (i / max(rungs - 1, 1)) * 2.0 * math.pi
        offset = math.sin(phase) * amp
        x1 = cx + offset
        x2 = cx - offset
        pts_a.append((x1, y))
        pts_b.append((x2, y))
        delay = round(i * 0.18, 2)
        anim_style = "" if reduced_motion else f"animation: ngRungPulse 3.6s ease-in-out {delay}s infinite;"
        svg_elements.append(
            f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" '
            f'stroke="#8DB99B" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.55" style="{anim_style}"/>'
        )

    def _build_smooth_path(pts: list[tuple[float, float]]) -> str:
        if not pts:
            return ""
        d = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for idx in range(len(pts) - 1):
            x0, y0 = pts[idx]
            x1, y1 = pts[idx + 1]
            ym = (y0 + y1) / 2.0
            d.append(f"C {x0:.1f} {ym:.1f}, {x1:.1f} {ym:.1f}, {x1:.1f} {y1:.1f}")
        return " ".join(d)

    path_a = _build_smooth_path(pts_a)
    path_b = _build_smooth_path(pts_b)

    strand_anim = "" if reduced_motion else "animation: ngHelixSway 7s ease-in-out infinite;"

    nodes_svg: list[str] = []
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pts_a, pts_b)):
        delay = round(i * 0.22, 2)
        node_anim = "" if reduced_motion else f"animation: ngNodeFloat 3.2s ease-in-out {delay}s infinite;"
        r_a = 3.2 if compact else 4.2
        r_b = 2.8 if compact else 3.6
        nodes_svg.append(
            f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="{r_a}" fill="#38A66A" stroke="#0B0F0D" stroke-width="1.2" style="{node_anim}"/>'
        )
        nodes_svg.append(
            f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="{r_b}" fill="#FFFFFF" stroke="#123D2B" stroke-width="1.2" opacity="0.92" style="{node_anim}"/>'
        )

    return f"""
    <div class="ng-dna-wrap" style="display:flex;justify-content:center;align-items:center;width:100%;">
      <style>
        @keyframes ngHelixSway {{
          0%, 100% {{ transform: translateX(0px) scaleX(1); }}
          50% {{ transform: translateX(0px) scaleX(0.92); }}
        }}
        @keyframes ngRungPulse {{
          0%, 100% {{ opacity: 0.35; }}
          50% {{ opacity: 0.85; }}
        }}
        @keyframes ngNodeFloat {{
          0%, 100% {{ transform: scale(1); opacity: 0.88; }}
          50% {{ transform: scale(1.18); opacity: 1; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
          .ng-dna-wrap * {{ animation: none !important; }}
        }}
      </style>
      <svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="neuro.gen DNA double helix">
        <defs>
          <radialGradient id="ngDnaGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#38A66A" stop-opacity="0.18"/>
            <stop offset="100%" stop-color="#0B0F0D" stop-opacity="0"/>
          </radialGradient>
        </defs>
        <circle cx="{cx:.1f}" cy="{height/2:.1f}" r="{width*0.42:.1f}" fill="url(#ngDnaGlow)"/>
        <g style="transform-origin:center;{strand_anim}">
          {''.join(svg_elements)}
          <path d="{path_a}" stroke="#38A66A" stroke-width="2.6" stroke-linecap="round" opacity="0.95"/>
          <path d="{path_b}" stroke="#FFFFFF" stroke-width="2.0" stroke-linecap="round" opacity="0.82"/>
          {''.join(nodes_svg)}
        </g>
      </svg>
    </div>
    """


def render_dna_helix(height: int = 240, compact: bool = False, reduced_motion: bool = False) -> None:
    """Render the animated DNA double helix directly inside Streamlit."""
    st.markdown(
        get_dna_helix_html(height=height, compact=compact, reduced_motion=reduced_motion),
        unsafe_allow_html=True,
    )
