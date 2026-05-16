import requests
import json
import os
import numpy as np
import time

# Configuration from the user
import os
API_KEY = os.environ.get("OPENROUTER_API_KEY", "your-api-key-here")
MODEL = "baidu/cobuddy:free"

class SOCIntelligence:
    def __init__(self, api_key=API_KEY):
        self.api_key = api_key
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.start_time = time.time()

    def _call_ai(self, system_prompt, user_prompt):
        try:
            response = requests.post(
                url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                data=json.dumps({
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ]
                }),
                timeout=15
            )
            res_data = response.json()
            if 'choices' in res_data:
                return res_data['choices'][0]['message']['content']
            return f"AI Error: {res_data.get('error', {}).get('message', 'Unknown response format')}"
        except Exception as e:
            return f"AI Connection Failed: {str(e)}"

    def generate_simulated_payload(self, state="baseline"):
        """
        Simulator: Generate high-fidelity synthetic physiological data.
        Returns a dictionary with raw signal values for 1 second of telemetry.
        """
        t = time.time() - self.start_time
        
        # Base values and noise
        noise = lambda scale: np.random.normal(0, scale)
        
        if state == "fear":
            eda = 5.0 + np.sin(t * 0.1) * 2.0 + noise(0.5)
            bvp = np.sin(t * 8.0) * 40.0 + noise(5.0) # Faster pulse
            temp = 34.5 + noise(0.1)
            acc = [noise(10.0), noise(10.0), noise(10.0)] # High movement
            stress_prob = 0.85 + noise(0.05)
        elif state == "stress":
            eda = 3.0 + np.sin(t * 0.05) * 1.0 + noise(0.2)
            bvp = np.sin(t * 6.0) * 30.0 + noise(3.0)
            temp = 33.8 + noise(0.05)
            acc = [noise(2.0), noise(2.0), noise(2.0)]
            stress_prob = 0.65 + noise(0.05)
        elif state == "panic":
            eda = 8.0 + noise(1.0)
            bvp = np.sin(t * 12.0) * 60.0 + noise(10.0) # Tachycardia
            temp = 35.2 + noise(0.2)
            acc = [noise(20.0), noise(20.0), noise(20.0)]
            stress_prob = 0.98 + noise(0.01)
        else: # Baseline
            eda = 1.2 + np.sin(t * 0.02) * 0.2 + noise(0.05)
            bvp = np.sin(t * 4.0) * 20.0 + noise(1.0) # Relaxed pulse
            temp = 32.5 + noise(0.05)
            acc = [noise(0.5), noise(0.5), noise(0.5)]
            stress_prob = 0.12 + noise(0.05)

        return {
            "eda": float(eda),
            "bvp": float(bvp),
            "temp": float(temp),
            "acc": [float(v) for v in acc],
            "stress_prob": float(stress_prob),
            "timestamp": t
        }

    def verify_identity(self, biometric_sample):
        """Mock identity verification based on physiological signature matching."""
        # In a real system, this would compare against a stored biometric profile
        match_score = 0.95 + np.random.normal(0, 0.03)
        return {
            "match": float(match_score),
            "authorized": match_score > 0.90,
            "signature": "PHYSIO-SIG-X882"
        }

    def copilot_query(self, query, recent_logs):
        """Layer 8: Interactive SOC Copilot."""
        system_prompt = (
            "You are the AEGIS SOC Copilot. Help the administrator analyze system state "
            "and logs using natural language. Be professional and security-focused."
        )
        user_prompt = f"Recent Logs:\n{recent_logs[-2000:]}\n\nAdministrator Query: {query}"
        return self._call_ai(system_prompt, user_prompt)

if __name__ == "__main__":
    soc = SOCIntelligence()
    print(json.dumps(soc.generate_simulated_payload("fear"), indent=2))
