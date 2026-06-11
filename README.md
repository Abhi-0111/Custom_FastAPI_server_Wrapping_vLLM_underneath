# FastAPI Server Wrapping vLLM Python API

## What this architecture is

Instead of running vLLM's built-in OpenAI-compatible HTTP server directly, you write your own FastAPI application that imports and controls the vLLM engine as a Python library. FastAPI handles everything a web server needs to do — receiving HTTP requests, validating inputs, sending responses, streaming tokens back to clients. vLLM handles everything an inference engine needs to do — managing GPU memory, scheduling batches, running the forward pass. Your code is the bridge between them.

The vLLM engine in this setup is not a separate process you send HTTP requests to. It is a Python object living inside your FastAPI process, in the same memory space, called directly as a library. This eliminates the network hop that Option 3 (gateway pattern) introduces.

---

## The two layers and what each one owns

**FastAPI layer — business logic**

This is your code. It owns everything that is specific to your product and your users. Authentication lives here — you decide what API keys are valid, which users belong to which tier, which requests are allowed through. Request validation lives here — you define your own request schema with whatever fields your product needs, not necessarily the OpenAI schema. Preprocessing lives here — prompt templates, system prompt injection, conversation history assembly, RAG retrieval, any transformation of the raw user input before it reaches the model. Per-user policies live here — token budgets, rate limits, maximum context lengths per subscription tier. Logging and observability live here — writing request metadata to your database, tracking token usage per user, recording latency. Post-processing lives here — filtering the model output, formatting it, appending metadata before sending back to the client.

**vLLM engine layer — inference**

This is vLLM's code. It owns everything GPU-related. The PagedAttention block allocator manages VRAM — allocating KV cache blocks as tokens are generated, freeing them when requests finish, sharing prefix blocks between requests with identical prompts. The continuous batching scheduler decides which requests run together in each forward pass, admits new requests when VRAM allows, preempts lower-priority requests when memory is tight. The chunked prefill logic splits long prompts into chunks interleaved with decode steps so existing users don't experience stalls. Tensor parallelism management coordinates multiple GPUs if your model requires sharding. The CUDA kernels execute the actual matrix multiplications, flash attention, and layer norm operations on the GPU hardware. None of this is your concern — you call `engine.generate()` and get tokens back.

---

## The request lifecycle in this architecture

A request enters through your FastAPI route handler. Your code authenticates the caller, validates the request body against your schema, and applies any preprocessing — assembling the full prompt from the user's message plus system prompt plus conversation history plus any retrieved RAG context. Your code then checks the user's token budget and determines the maximum tokens allowed for this request.

Your code creates a SamplingParams object specifying temperature, top-p, max tokens, and any other generation parameters, then calls the vLLM AsyncLLMEngine's generate method with the assembled prompt and parameters. This call does not block. It returns an async generator.

Your FastAPI route handler wraps that async generator in a StreamingResponse. As vLLM generates each token — one per decode step — your code receives it from the generator, optionally transforms it, and yields it to the HTTP response stream. The client receives tokens in real time as they are generated rather than waiting for the full completion.

After the request finishes, your code logs the actual token counts to your database, deducts from the user's budget, records latency, and any other bookkeeping your product requires.

---

## Why AsyncLLMEngine specifically, not LLMEngine

vLLM provides two engine classes. LLMEngine is synchronous — it blocks the calling thread until generation completes. This is fine for batch offline processing but catastrophic for a web server because one blocking request freezes the entire FastAPI process, preventing all other concurrent requests from being served.

AsyncLLMEngine is asynchronous — it integrates with Python's asyncio event loop. FastAPI is also async. When your route handler awaits the engine's generate method, FastAPI's event loop can continue handling other incoming requests while the GPU works. This is how one FastAPI process handles hundreds of concurrent users — the event loop switches between requests while they wait for GPU output, keeping the CPU fully utilized between GPU steps.

---

## What your schema looks like vs the OpenAI schema

The OpenAI schema is designed to be general — it serves any use case, any model, any application. Your schema is designed for your specific product. You can add fields the OpenAI schema doesn't have — a user_id for per-user tracking, a conversation_id for session management, a mode field that selects between different prompt templates, a document_context field for RAG content. You can remove fields your product doesn't expose — most applications don't need to expose top-k, frequency penalty, presence penalty, or logit bias to end users. You can rename fields to match your product's terminology.

The tradeoff is that third-party LLM client libraries built for the OpenAI schema won't work with your custom schema out of the box. If interoperability with the OpenAI ecosystem matters, you can implement both — a custom route for your product's native clients and an OpenAI-compatible route that maps to your internal schema for third-party integrations.

---

## Process and deployment model

In this architecture, your FastAPI application and the vLLM engine run in the same operating system process. This means they share memory — the vLLM engine's CUDA context, its GPU memory allocations, its block pool, and your application's Python objects all live in one process. There is no serialization cost for passing prompts to the engine or receiving tokens back.

For deployment you run this as a single process, typically with uvicorn as the ASGI server that drives FastAPI's async event loop. You run one instance per GPU node — or per GPU group if using tensor parallelism. A load balancer in front routes incoming requests across multiple instances for horizontal scaling.

The vLLM engine initializes at process startup — loading model weights into GPU memory, running the dummy forward pass to measure activation memory, pre-allocating the KV cache block pool. Startup takes 30-120 seconds depending on model size. After that the process is ready to serve and stays alive indefinitely, handling requests as they arrive.

---

## When this architecture is the right choice

Use this pattern when your product requires business logic that is too tightly coupled to the inference call to cleanly separate into a gateway. Per-request prompt assembly using data fetched from your database, dynamic token budgets that depend on user state checked at request time, output filtering that needs to stream tokens and potentially interrupt generation early — these all benefit from living in the same process as the engine rather than in a separate gateway service.

Use the simpler gateway pattern instead when your business logic is genuinely independent of the inference call — static auth checks, fixed rate limits, uniform logging — and you want a cleaner operational separation between your application code and the inference infrastructure.

Use vLLM's built-in server directly when you have no custom business logic and just want to expose a model as quickly as possible.
