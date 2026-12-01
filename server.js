#!/usr/bin/env node
/*
 * server.js — start PeakCut (python -m studio.server) with a free Cloudflare
 * quick tunnel, on port 5000. Like om.js, but also wires up the AI settings so
 * a saved key is actually used.
 *
 * AI: set PEAKCUT_AI_KEY (and optionally PEAKCUT_AI_PROVIDER / PEAKCUT_AI_MODELS)
 * in your environment (or in a .env file) before starting. server.js writes
 * these into data/ai.json before launching, so the running app picks them up.
 *
 * Run:  node server.js
 */
import fs from "node:fs";
import path from "node:path";
import net from "node:net";
import https from "node:https";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const APP_PORT = 25812;
const PROJECT_DIR = __dirname;
const DATA_DIR = path.join(PROJECT_DIR, "data");
const AI_FILE = path.join(DATA_DIR, "ai.json");

const BIN = process.platform === "win32" ? "cloudflared.exe" : "cloudflared";
const CLOUDFLARED_BIN = path.join(__dirname, BIN);
const TUNNEL_URL_REGEX = /https:\/\/[a-z0-9-]+\.trycloudflare\.com/;

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function run(command, args = []) {
    const result = spawnSync(command, args, { encoding: "utf8", stdio: "pipe" });
    if (result.error) {
        return { success: false, stdout: "" };
    }
    if (result.status !== 0) {
        if (result.stderr) console.error(result.stderr);
        return { success: false, stdout: result.stdout || "" };
    }
    return { success: true, stdout: result.stdout || "" };
}

function downloadFile(url, destination, redirects = 0) {
    return new Promise((resolve, reject) => {
        if (redirects > 10) {
            reject(new Error("Too many download redirects"));
            return;
        }
        const request = https.get(url, response => {
            const status = response.statusCode || 0;
            if (status >= 300 && status < 400 && response.headers.location) {
                const nextUrl = new URL(response.headers.location, url).href;
                response.resume();
                downloadFile(nextUrl, destination, redirects + 1)
                    .then(resolve)
                    .catch(reject);
                return;
            }
            if (status !== 200) {
                response.resume();
                reject(new Error(`Download failed with HTTP ${status}`));
                return;
            }
            const output = fs.createWriteStream(destination);
            response.pipe(output);
            output.on("finish", () => output.close(resolve));
            output.on("error", error => {
                fs.rmSync(destination, { force: true });
                reject(error);
            });
        });
        request.setTimeout(30000, () => request.destroy(new Error("Download timed out")));
        request.on("error", reject);
    });
}

async function installCloudflared() {
    if (fs.existsSync(CLOUDFLARED_BIN)) {
        console.log("cloudflared already exists");
        return true;
    }

    let url;
    const arch = process.arch === "x64" ? "amd64" : "arm64";
    if (process.platform === "win32") {
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe";
    } else if (process.platform === "linux") {
        url = `https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${arch}`;
    } else if (process.platform === "darwin") {
        url = `https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-${arch}`;
    } else {
        console.error("Automatic cloudflared download is not supported on this platform.");
        return false;
    }

    console.log("Downloading cloudflared...");
    try {
        await downloadFile(url, CLOUDFLARED_BIN);
        if (process.platform !== "win32") {
            fs.chmodSync(CLOUDFLARED_BIN, 0o755);
        }
        if (!run(CLOUDFLARED_BIN, ["--version"]).success) {
            fs.rmSync(CLOUDFLARED_BIN, { force: true });
            throw new Error("Downloaded cloudflared could not run");
        }
        console.log("cloudflared installed");
        return true;
    } catch (error) {
        console.error("Installation failed:", error.message);
        return false;
    }
}

function loadDotEnv() {
    const envFile = path.join(PROJECT_DIR, ".env");
    if (!fs.existsSync(envFile)) return;
    for (const line of fs.readFileSync(envFile, "utf8").split("\n")) {
        const t = line.trim();
        if (!t || t.startsWith("#") || !t.includes("=")) continue;
        const idx = t.indexOf("=");
        const key = t.slice(0, idx).trim();
        const value = t.slice(idx + 1).trim().replace(/^["']|["']$/g, "");
        if (process.env[key] === undefined) process.env[key] = value;
    }
}

/*
 * Make the AI settings actually present. The app only uses data/ai.json (or
 * .env) — server.js writes the key from the environment into ai.json so the
 * running server really has it. If a key is already saved in ai.json, that is
 * kept unless PEAKCUT_AI_KEY is explicitly given.
 */
function configureAI() {
    const provider = (process.env.PEAKCUT_AI_PROVIDER || "").trim().toLowerCase() || "gemini";
    const model = (process.env.PEAKCUT_AI_MODELS || "").trim() || "gemini-2.5-flash";
    const key = (process.env.PEAKCUT_AI_KEY || "").trim();

    let existing = {};
    if (fs.existsSync(AI_FILE)) {
        try {
            existing = JSON.parse(fs.readFileSync(AI_FILE, "utf8"));
        } catch {
            existing = {};
        }
    }

    const finalKey = key || (existing.key || "");
    const finalModels = existing.models && existing.models.length ? existing.models : model.split(",").map(s => s.trim()).filter(Boolean);
    const finalProvider = existing.provider || provider;

    const cfg = {
        provider: finalProvider,
        models: finalModels,
        base_url: existing.base_url || "",
        key: finalKey
    };

    fs.mkdirSync(DATA_DIR, { recursive: true });
    fs.writeFileSync(AI_FILE, JSON.stringify(cfg), "utf8");

    if (finalKey.startsWith("PASTE") || !finalKey) {
        console.warn("\n[AI] No real API key found in data/ai.json or PEAKCUT_AI_KEY.");
        console.warn("[AI] AI will NOT work until a key is set. Get one at https://aistudio.google.com/apikey");
        console.warn("[AI] Then set PEAKCUT_AI_KEY or paste it in Settings -> AI.\n");
    } else {
        console.log(`[AI] Using ${finalProvider} with model(s): ${finalModels.join(", ")} (key ends ...${finalKey.slice(-4)})`);
    }
}

function waitForPort(port, timeoutMs) {
    return new Promise((resolve, reject) => {
        const start = Date.now();
        const attempt = () => {
            const sock = net.connect(port, "127.0.0.1");
            sock.once("connect", () => { sock.destroy(); resolve(true); });
            sock.once("error", () => {
                sock.destroy();
                if (Date.now() - start > timeoutMs) {
                    reject(new Error(`PeakCut did not open port ${port} in time`));
                } else {
                    setTimeout(attempt, 1000);
                }
            });
        };
        attempt();
    });
}

function startApp() {
    const python = process.platform === "win32" ? "python" : "python3";
    const app = spawn(
        python,
        ["-u", "-m", "studio.server"],
        {
            cwd: PROJECT_DIR,
            stdio: "inherit",
            env: {
                ...process.env,
                PEAKCUT_HOST: "0.0.0.0",
                PEAKCUT_PORT: String(APP_PORT)
            }
        }
    );
    app.on("error", error => console.error("Application startup error:", error.message));
    const done = new Promise(resolve => {
        app.on("exit", (code, signal) => {
            console.log(`PeakCut exited. Code: ${code}, Signal: ${signal}`);
            resolve(code ?? 1);
        });
    });
    return { app, done };
}

function startTunnel() {
    return new Promise((resolve, reject) => {
        const proc = spawn(
            CLOUDFLARED_BIN,
            ["tunnel", "--url", `http://localhost:${APP_PORT}`],
            { cwd: __dirname }
        );

        let resolved = false;
        const timer = setTimeout(() => {
            if (!resolved) {
                resolved = true;
                proc.kill();
                reject(new Error("Timed out waiting for the tunnel URL"));
            }
        }, 90000);

        let buffer = "";
        const parser = chunk => {
            buffer += chunk.toString();
            const match = buffer.match(TUNNEL_URL_REGEX);
            if (match && !resolved) {
                resolved = true;
                clearTimeout(timer);
                console.log(`\nPeakCut is public at: ${match[0]}\n`);
                resolve({ proc, url: match[0] });
            }
        };

        proc.stdout.on("data", parser);
        proc.stderr.on("data", parser);
        proc.on("error", error => {
            if (!resolved) {
                resolved = true;
                clearTimeout(timer);
                reject(error);
            }
        });
        proc.on("exit", code => {
            if (!resolved) {
                resolved = true;
                clearTimeout(timer);
                reject(new Error(`cloudflared exited with code ${code} before printing a URL`));
            }
        });
    });
}

async function main() {
    let appProc;
    let tunnelProc;

    const shutdown = signal => {
        console.log(`Stopping application and tunnel (${signal})...`);
        if (appProc && appProc.exitCode === null && appProc.signalCode === null) {
            appProc.kill(signal);
        }
        if (tunnelProc && tunnelProc.exitCode === null && tunnelProc.signalCode === null) {
            tunnelProc.kill(signal);
        }
    };

    process.on("SIGINT", () => shutdown("SIGINT"));
    process.on("SIGTERM", () => shutdown("SIGTERM"));

    try {
        loadDotEnv();
        configureAI();

        if (!await installCloudflared()) {
            throw new Error("cloudflared is not available");
        }

        console.log(`Starting PeakCut on http://localhost:${APP_PORT} ...`);
        const app = startApp();
        appProc = app.app;

        await waitForPort(APP_PORT, 300000);

        console.log("Creating Cloudflare tunnel (domain is created automatically)...");
        const tunnel = await startTunnel();
        tunnelProc = tunnel.proc;

        const exitCode = await app.done;
        process.exitCode = exitCode;
    } catch (error) {
        console.error("\nError:", error.message);
        process.exitCode = 1;
    } finally {
        shutdown("SIGTERM");
    }
}

main();
