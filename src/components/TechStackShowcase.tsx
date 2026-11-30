import React from "react";
import "./TechStackShowcase.css";

const TECHNOLOGIES = [
  { name: "Python", category: "Core language", icon: "python", color: "3776AB" },
  { name: "TypeScript", category: "Frontend language", icon: "typescript", color: "3178C6" },
  { name: "React", category: "User interface", icon: "react", color: "61DAFB" },
  { name: "Vite", category: "Frontend tooling", icon: "vite", color: "646CFF" },
  { name: "PyTorch", category: "Neural learning", icon: "pytorch", color: "EE4C2C" },
  { name: "scikit-learn", category: "Machine learning", icon: "scikitlearn", color: "F7931E" },
  { name: "Streamlit", category: "Data applications", icon: "streamlit", color: "FF4B4B" },
  { name: "FastAPI", category: "Python API", icon: "fastapi", color: "009688" },
  { name: "SQLite", category: "Persistence", icon: "sqlite", color: "74AADB" },
  { name: "Tailwind CSS", category: "Styling", icon: "tailwindcss", color: "06B6D4" },
  { name: "Google Gemini", category: "Generative AI", icon: "googlegemini", color: "8E75B2" },
  { name: "GitHub", category: "Source control", icon: "github", color: "FFFFFF" },
];

// Deterministic positions avoid random layout shifts while keeping the particle field lively.
const PARTICLES = Array.from({ length: 48 }, (_, index) => ({
  left: `${(index * 37 + 11) % 100}%`,
  top: `${(index * 61 + 7) % 100}%`,
  delay: `${-((index * 0.43) % 12)}s`,
  duration: `${8 + ((index * 13) % 10)}s`,
  size: `${2 + (index % 3)}px`,
}));

export default function TechStackShowcase() {
  return (
    <section className="ng-tech-section" aria-labelledby="ng-tech-title">
      <div className="ng-tech-particles" aria-hidden="true">
        {PARTICLES.map((particle, index) => (
          <span
            className="ng-tech-particle"
            key={index}
            style={{
              left: particle.left,
              top: particle.top,
              animationDelay: particle.delay,
              animationDuration: particle.duration,
              width: particle.size,
              height: particle.size,
            }}
          />
        ))}
      </div>
      <div className="ng-tech-content">
        <div className="ng-tech-heading">
          <div className="ng-tech-eyebrow"><span /> BUILT WITH A CONNECTED AI TOOLCHAIN</div>
          <h2 id="ng-tech-title">The technology behind <span>neuro.gen</span></h2>
          <p>Neural learning, symbolic reasoning, and a live workspace—powered by the tools below.</p>
        </div>
        <div className="ng-tech-grid">
          {TECHNOLOGIES.map((technology, index) => (
            <article
              className="ng-tech-card"
              key={technology.name}
              style={{ "--tech-color": `#${technology.color}`, "--card-index": index } as React.CSSProperties}
            >
              <div className="ng-tech-icon-wrap">
                <img
                  className="ng-tech-icon"
                  src={`https://cdn.simpleicons.org/${technology.icon}/${technology.color}`}
                  alt={`${technology.name} original logo`}
                  loading="lazy"
                  decoding="async"
                />
                <span className="ng-tech-icon-glow" aria-hidden="true" />
              </div>
              <div className="ng-tech-name">{technology.name}</div>
              <div className="ng-tech-category">{technology.category}</div>
              <span className="ng-tech-card-particle" aria-hidden="true" />
            </article>
          ))}
        </div>
        <div className="ng-tech-footer"><span className="ng-tech-status-dot" /> Neural + symbolic systems · working together</div>
      </div>
    </section>
  );
}
