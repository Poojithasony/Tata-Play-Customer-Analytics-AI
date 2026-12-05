import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm
from llm_client import call_llm

mock_llm.reset()

# Count every API request, including retries
request_count = 0
original_post = mock_llm.post

def counting_post(*args, **kwargs):
    global request_count
    request_count += 1
    return original_post(*args, **kwargs)

mock_llm.post = counting_post

messages = [
    {"role": "user", "content": "Say hello."}
]

success_count = 0

for i in range(30):
    call_llm(messages)
    success_count += 1

print("RATE LIMIT VERIFICATION")
print("Successful responses:", success_count)
print("Actual API requests:", request_count)
print("Expected API requests: 33")
print("Verification:", request_count == 33)