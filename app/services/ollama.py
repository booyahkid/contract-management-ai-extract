import requests
import json
from typing import Dict, Any, Union
from ..config import settings
from ..utils.parser import clean_date, clean_amount

class OllamaService:
    def __init__(self):
        self.base_url = settings.ollama_base_url
        self.model = settings.ollama_model
    
    async def generate(self, prompt: str, extract_json: bool = True) -> Union[str, Dict[str, Any]]:
        """Generate response from Ollama"""
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "top_p": 0.9
                    }
                },
                timeout=60
            )
            
            if response.status_code != 200:
                raise Exception(f"Ollama API call failed: {response.status_code}")
            
            result = response.json()["response"].strip()
            
            if extract_json:
                return self._extract_and_clean_json(result)
            else:
                return result
                
        except requests.RequestException as e:
            raise Exception(f"Ollama connection failed: {str(e)}")
    
    async def generate_chat_response(self, prompt: str) -> str:
        """Generate chat response (text only)"""
        return await self.generate(prompt, extract_json=False)
    
    def _extract_and_clean_json(self, result: str) -> Dict[str, Any]:
        """Extract and clean JSON from LLM response"""
        # Find JSON object in response
        start_idx = result.find('{')
        end_idx = result.rfind('}') + 1
        
        if start_idx == -1 or end_idx == 0:
            raise Exception("No valid JSON found in LLM response")
        
        json_str = result[start_idx:end_idx]
        
        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise Exception(f"Failed to parse JSON: {str(e)}")
        
        # Clean and validate data for contract extraction
        cleaned_data = {
            "contract_type": str(parsed.get("contract_type", "")).strip(),
            "contract_number": str(parsed.get("contract_number", "")).strip(),
            "contract_name": str(parsed.get("contract_name", "")).strip(),
            "department": str(parsed.get("department", "")).strip(),
            "contract_date": clean_date(parsed.get("contract_date", "")),
            "start_date": clean_date(parsed.get("start_date", "")),
            "end_date": clean_date(parsed.get("end_date", "")),
            "ats_amount": clean_amount(parsed.get("ats_amount", 0)),
            "jsl_amount": clean_amount(parsed.get("jsl_amount", 0)),
            "subscription_amount": clean_amount(parsed.get("subscription_amount", 0)),
            "category": str(parsed.get("category", "")).strip(),
            "sub_category": str(parsed.get("sub_category", "")).strip(),
            "item": str(parsed.get("item", "")).strip(),
            "vendor": str(parsed.get("vendor", "")).strip(),
            "pic_user_name": str(parsed.get("pic_user_name", "")).strip(),
            "pic_ipm_name": str(parsed.get("pic_ipm_name", "")).strip(),
            "notes": str(parsed.get("notes", "")).strip()
        }
        
        return cleaned_data
    
    async def health_check(self) -> Dict[str, str]:
        """Check Ollama service health"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_available = any(self.model in model.get("name", "") for model in models)
                return {
                    "status": "connected",
                    "model": "available" if model_available else "missing",
                    "model_name": self.model
                }
            else:
                return {"status": "disconnected", "model": "unknown", "model_name": self.model}
        except requests.RequestException:
            return {"status": "disconnected", "model": "unknown", "model_name": self.model}
