import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import express, { Request, Response } from "express";
import { createServer as createViteServer } from "vite";

const execFileAsync = promisify(execFile);
const ROOT_DIR = process.cwd();
const BRIDGE_SCRIPT = path.resolve(ROOT_DIR, "api", "preview_bridge.py");

const ALLOWED_ACTIONS = new Set([
  "state",
  "dataset_preview",
  "dataset_upload",
  "dataset_clean",
  "train_neural",
  "neural_predict",
  "symbolic_infer",
  "rule_create",
  "rule_update",
  "rule_delete",
  "hybrid_analyze",
  "run_experiment",
  "kg_create_entity",
  "kg_delete_entity",
  "kg_create_rel",
  "kg_delete_rel",
  "api_key_create",
  "api_key_revoke",
]);

async function callPythonBridge(action: string, payload: Record<string, unknown> = {}) {
  if (!ALLOWED_ACTIONS.has(action)) {
    throw new Error(`Unsupported bridge action: ${action}`);
  }
  return new Promise<{ ok: boolean; data?: unknown; error?: string }>((resolve, reject) => {
    const child = execFile(
      "python3",
      [BRIDGE_SCRIPT, action],
      { cwd: ROOT_DIR, maxBuffer: 10 * 1024 * 1024, timeout: 30000 },
      (err, stdout, stderr) => {
        const raw = stdout?.trim();
        if (raw) {
          try {
            const parsed = JSON.parse(raw);
            resolve(parsed);
            return;
          } catch {
            // Fall through to error handling
          }
        }
        if (err) {
          reject(new Error(stderr?.trim() || err.message));
          return;
        }
        resolve({ ok: false, error: "Empty response from Python bridge." });
      }
    );
    child.stdin?.write(JSON.stringify(payload));
    child.stdin?.end();
  });
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: "4mb" }));

  // Health & bridge endpoints
  app.get("/api/v1/health", async (_req: Request, res: Response) => {
    try {
      const result = await callPythonBridge("state", {});
      res.json({ status: "healthy", service: "neuro.gen", summary: (result.data as any)?.summary ?? {} });
    } catch (err) {
      res.status(500).json({ status: "error", detail: (err as Error).message });
    }
  });

  app.get("/api/bridge/state", async (_req: Request, res: Response) => {
    try {
      const result = await callPythonBridge("state", {});
      if (!result.ok) {
        res.status(400).json({ detail: result.error });
        return;
      }
      res.json(result.data);
    } catch (err) {
      res.status(500).json({ detail: (err as Error).message });
    }
  });

  app.post("/api/bridge/:action", async (req: Request, res: Response) => {
    const action = String(req.params.action || "");
    if (!ALLOWED_ACTIONS.has(action)) {
      res.status(404).json({ detail: "Action not found" });
      return;
    }
    try {
      const result = await callPythonBridge(action, req.body ?? {});
      if (!result.ok) {
        res.status(400).json({ detail: result.error || "Python execution error" });
        return;
      }
      res.json(result.data);
    } catch (err) {
      res.status(500).json({ detail: (err as Error).message });
    }
  });

  // Also expose the v1 API endpoints directly in preview mode
  app.post("/api/v1/neural/predict", async (req: Request, res: Response) => {
    try {
      const result = await callPythonBridge("neural_predict", req.body ?? {});
      if (!result.ok) {
        res.status(400).json({ detail: result.error });
        return;
      }
      res.json(result.data);
    } catch (err) {
      res.status(500).json({ detail: (err as Error).message });
    }
  });

  app.post("/api/v1/symbolic/infer", async (req: Request, res: Response) => {
    try {
      const result = await callPythonBridge("symbolic_infer", req.body ?? {});
      if (!result.ok) {
        res.status(400).json({ detail: result.error });
        return;
      }
      res.json(result.data);
    } catch (err) {
      res.status(500).json({ detail: (err as Error).message });
    }
  });

  app.post("/api/v1/hybrid/analyze", async (req: Request, res: Response) => {
    try {
      const result = await callPythonBridge("hybrid_analyze", req.body ?? {});
      if (!result.ok) {
        res.status(400).json({ detail: result.error });
        return;
      }
      res.json(result.data);
    } catch (err) {
      res.status(500).json({ detail: (err as Error).message });
    }
  });

  app.get("/api/v1/experiments", async (_req: Request, res: Response) => {
    try {
      const result = await callPythonBridge("state", {});
      res.json({ experiments: (result.data as any)?.experiments ?? [] });
    } catch (err) {
      res.status(500).json({ detail: (err as Error).message });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(ROOT_DIR, "dist");
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get("*", (_req, res) => {
        res.sendFile(path.resolve(distDir, "index.html"));
      });
    }
  }

  // Silence unused import warning cleanly while keeping promisify available
  void execFileAsync;

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`neuro.gen preview server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
