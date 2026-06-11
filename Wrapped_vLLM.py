from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import StreamingResponse
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
from pydantic import BaseModel
import asyncio, uuid

# initialize vLLM engine directly (not the HTTP server)
engine_args = AsyncEngineArgs(
    model="meta-llama/Llama-2-7b-hf",
    gpu_memory_utilization=0.90,
)
engine = AsyncLLMEngine.from_engine_args(engine_args)

app = FastAPI()

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.8
    user_id: str  # custom field OpenAI schema doesn't have

# your own auth logic
async def verify_api_key(request: Request):
    key = request.headers.get("X-API-Key")
    if key not in VALID_KEYS:
        raise HTTPException(status_code=401)

@app.post("/generate")
async def generate(
    req: GenerateRequest,
    _=Depends(verify_api_key)
):
    # custom preprocessing
    prompt = apply_your_prompt_template(req.prompt, req.user_id)

    # custom token budget per user tier
    max_tokens = get_user_token_budget(req.user_id, req.max_tokens)

    params = SamplingParams(
        temperature=req.temperature,
        max_tokens=max_tokens,
    )

    # log to your database
    await log_request(req.user_id, prompt)

    # stream tokens
    async def token_stream():
        request_id = str(uuid.uuid4())
        async for output in engine.generate(prompt, params, request_id):
            token = output.outputs[0].text
            yield f"data: {token}\n\n"

    return StreamingResponse(token_stream(), media_type="text/event-stream")