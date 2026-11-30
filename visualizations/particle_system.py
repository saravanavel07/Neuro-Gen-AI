"""Lightweight CSS micro-particle field and live ambient motion layer."""

from __future__ import annotations

import streamlit as st


def inject_particle_background(enabled: bool = True, reduced_motion: bool = False) -> None:
    """
    Inject a non-blocking, GPU-composited floating mini-particle system.
    Runs via pure CSS keyframes so animations continue smoothly across reruns.
    """
    if not enabled or reduced_motion:
        return

    particles = [
        (8, 18, 3, 18, 0.0, "#38A66A"),
        (16, 72, 2, 22, -4.0, "#8DB99B"),
        (24, 34, 2.5, 20, -8.0, "#38A66A"),
        (33, 84, 3, 25, -2.5, "#FFFFFF"),
        (42, 22, 2, 19, -11.0, "#8DB99B"),
        (51, 61, 3, 24, -6.0, "#38A66A"),
        (60, 14, 2, 21, -13.0, "#FFFFFF"),
        (68, 76, 2.5, 23, -3.5, "#8DB99B"),
        (77, 42, 3, 19, -9.5, "#38A66A"),
        (84, 88, 2, 26, -7.0, "#8DB99B"),
        (91, 28, 2.5, 20, -5.0, "#FFFFFF"),
        (95, 58, 2, 22, -12.0, "#38A66A"),
        (12, 48, 2, 27, -14.0, "#8DB99B"),
        (46, 90, 2.5, 21, -1.5, "#38A66A"),
        (72, 12, 2, 24, -10.0, "#FFFFFF"),
    ]

    dots_html = "\n".join(
        f'<span class="ng-particle" style="left:{x}%;top:{y}%;width:{size}px;height:{size}px;'
        f'background:{color};animation-duration:{dur}s;animation-delay:{delay}s;"></span>'
        for x, y, size, dur, delay, color in particles
    )

    st.markdown(
        f"""
        <style>
        .ng-particle-field {{
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
        }}
        .ng-particle {{
            position: absolute;
            border-radius: 50%;
            opacity: 0.28;
            animation-name: ngParticleDrift;
            animation-timing-function: ease-in-out;
            animation-iteration-count: infinite;
        }}
        @keyframes ngParticleDrift {{
            0%   {{ transform: translate3d(0px, 0px, 0); opacity: 0.15; }}
            25%  {{ transform: translate3d(14px, -22px, 0); opacity: 0.42; }}
            50%  {{ transform: translate3d(-10px, -44px, 0); opacity: 0.25; }}
            75%  {{ transform: translate3d(18px, -20px, 0); opacity: 0.40; }}
            100% {{ transform: translate3d(0px, 0px, 0); opacity: 0.15; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .ng-particle-field {{ display: none; }}
        }}
        </style>
        <div class="ng-particle-field" aria-hidden="true">
            {dots_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
