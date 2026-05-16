import http.server
import socketserver
import json
import os
import requests
import time
from src.soc_intelligence import SOCIntelligence

soc_intel = SOCIntelligence()

API_KEY = os.environ.get("OPENROUTER_API_KEY", "your-api-key-here")
MODEL = "baidu/cobuddy:free"

# Global state for simulation
current_sim_state = "baseline"

class AegisHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/logs':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            
            log_data = ""
            if os.path.exists("live_training_log.txt"):
                try:
                    with open("live_training_log.txt", "rb") as f:
                        f.seek(0, os.SEEK_END)
                        size = f.tell()
                        f.seek(max(0, size - 5000)) # Read last 5KB
                        log_data = f.read().decode('utf-8', errors='ignore')
                except:
                    log_data = "Error reading logs."
            
            self.wfile.write(json.dumps({"logs": log_data}).encode())
        
        elif self.path == '/api/telemetry':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            
            payload = soc_intel.generate_simulated_payload(current_sim_state)
            # Add multi-task predictions (mocked for simulation)
            payload["predictions"] = {
                "stress": payload["stress_prob"],
                "emotion": "calm" if current_sim_state == "baseline" else "fear",
                "anomaly": payload["stress_prob"] * 0.5,
                "fatigue": 0.2 + (0.1 if current_sim_state == "stress" else 0.0),
                "confidence": 0.94 + (time.time() % 0.05)
            }
            self.wfile.write(json.dumps(payload).encode())

        else:
            super().do_GET()

    def do_POST(self):
        global current_sim_state
        
        if self.path == '/api/analyze':
            content_length = int(self.headers['Content-Length'])
            post_data = json.loads(self.rfile.read(content_length))
            
            analysis_type = post_data.get('type', 'audit')
            
            if analysis_type == 'strategy':
                system_prompt = "You are the REMP SS Strategic AI. Analyze the training logs (accuracy/loss) and suggest 3 technical improvements for the 1D-CNN architecture or training loop to improve generalization. Be concise."
            else:
                system_prompt = "You are the REMP SS Security Auditor. Analyze the training logs and give a high-level security assessment. Focus on whether the model is 'thinking like a guardian' (prioritizing Stress Recall)."

            try:
                response = requests.post(
                    url="https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {API_KEY}",
                        "Content-Type": "application/json",
                    },
                    data=json.dumps({
                        "model": MODEL,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"Latest Logs:\n{post_data['logs'][-2000:]}"}
                        ]
                    })
                )
                res_data = response.json()
                if 'choices' in res_data:
                    analysis = res_data['choices'][0]['message']['content']
                else:
                    analysis = f"Audit Error: {res_data.get('error', {}).get('message', 'Unknown API Error')}"
            except Exception as e:
                analysis = f"Analysis failed: {str(e)}"

            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"analysis": analysis}).encode())

        elif self.path == '/api/soc/copilot':
            content_length = int(self.headers['Content-Length'])
            post_data = json.loads(self.rfile.read(content_length))
            
            log_data = ""
            if os.path.exists("live_training_log.txt"):
                with open("live_training_log.txt", "r") as f:
                    log_data = f.read()
            
            response = soc_intel.copilot_query(post_data['query'], log_data)
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"response": response}).encode())

        elif self.path == '/api/soc/simulate':
            content_length = int(self.headers['Content-Length'])
            post_data = json.loads(self.rfile.read(content_length))
            
            current_sim_state = post_data.get('state', 'baseline')
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "Simulation state updated", "state": current_sim_state}).encode())

        elif self.path == '/api/identity':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            
            verification = soc_intel.verify_identity(None)
            self.wfile.write(json.dumps(verification).encode())

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

class AegisTCPServer(socketserver.TCPServer):
    allow_reuse_address = True

PORT = 8000
print(f"Starting Aegis API on port {PORT}...")
with AegisTCPServer(("", PORT), AegisHandler) as httpd:
    httpd.serve_forever()
