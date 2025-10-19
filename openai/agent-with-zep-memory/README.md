# AI Agent with Zep Memory Integration

A powerful AI agent implementation that combines OpenAI's GPT models with Zep's long-term memory capabilities. This agent can remember conversations, maintain context across sessions, and provide personalized responses based on previous interactions.

## Features

- 🤖 **OpenAI Integration**: Uses OpenAI's latest GPT models for intelligent responses
- 🧠 **Long-term Memory**: Leverages Zep's memory system to remember conversations and context
- 💬 **Session Management**: Maintains separate conversation sessions with unique memory contexts
- 🔄 **Async Support**: Fully asynchronous implementation for better performance
- 📊 **Session Summaries**: Get detailed summaries of conversation sessions
- 🛠️ **Easy Integration**: Simple API for integrating into your applications

## Prerequisites

- Python 3.11 or higher
- OpenAI API key
- Zep API key

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
# or if using uv:
uv sync
```

3. Set up environment variables:

```bash
# Copy the example environment file
cp .env .env

# Edit .env with your actual API keys
OPENAI_API_KEY=your_openai_api_key_here
ZEP_API_KEY=your_zep_api_key_here
```

## Quick Start

### Web Interface


1. **Run the Streamlit app:**
   ```bash
   python run_streamlit.py
   ```
   
   Or directly with Streamlit:
   ```bash
   streamlit run streamlit_app.py
   ```

3. **Open your browser** to `http://localhost:8501`

4. **Enter your API keys** in the sidebar and initialize a session to start chatting!


## API Reference

### ZepMemoryAgent

#### Constructor Parameters

- `name` (str): Name of the agent (default: "AI Assistant")
- `system_message` (str): Initial system message for the agent
- `zep_api_key` (str, optional): Zep API key (uses ZEP_API_KEY env var if not provided)
- `openai_api_key` (str, optional): OpenAI API key (uses OPENAI_API_KEY env var if not provided)
- `model` (str): OpenAI model to use (default: "gpt-4")
- `temperature` (float): Temperature for OpenAI responses (default: 0.7)
- `max_tokens` (int): Maximum tokens for OpenAI responses (default: 1000)
- `min_fact_rating` (float): Minimum fact rating for Zep memory retrieval (default: 0.5)

#### Methods

- `create_session(session_id: str)`: Create a new conversation session
- `generate_response(user_input: str, user_name: str = "User")`: Generate a response with memory context
- `get_memory_context()`: Retrieve relevant context from memory
- `get_session_summary()`: Get a summary of the current session
- `add_user_message(content: str, user_name: str = "User")`: Add a user message to memory
- `add_assistant_message(content: str)`: Add an assistant message to memory

## Advanced Usage

### Custom System Messages

```python
agent = ZepMemoryAgent(
    system_message="""You are a specialized coding assistant. 
    You help developers with programming questions and remember 
    their coding preferences and project details."""
)
```

### Session Management

```python
# Create multiple sessions for different users or topics
await agent.create_session("user_alice_session")
await agent.create_session("user_bob_session")

# Each session maintains separate memory
```

### Memory Configuration

```python
agent = ZepMemoryAgent(
    min_fact_rating=0.8,  # Only retrieve high-confidence facts
    max_tokens=2000,       # Allow longer responses
    temperature=0.3       # More focused responses
)
```

## Error Handling

The agent includes comprehensive error handling:

- API key validation
- Network error handling
- Graceful degradation when memory is unavailable
- Session validation

## Examples

### Customer Support Bot

```python
agent = ZepMemoryAgent(
    name="SupportBot",
    system_message="""You are a customer support agent. 
    Remember customer issues, preferences, and previous interactions 
    to provide personalized support."""
)

await agent.create_session(f"customer_{customer_id}")
response = await agent.generate_response(customer_message, customer_name)
```

### Personal Assistant

```python
agent = ZepMemoryAgent(
    name="PersonalAssistant",
    system_message="""You are a personal assistant. 
    Remember user preferences, schedules, and important information 
    to provide helpful reminders and suggestions."""
)

await agent.create_session("personal_session")
response = await agent.generate_response("What meetings do I have today?")
```

## Troubleshooting

### Common Issues

1. **API Key Errors**: Ensure your OpenAI and Zep API keys are correctly set in the `.env` file
2. **Memory Not Working**: Check that your Zep API key has proper permissions
3. **Session Errors**: Make sure to call `create_session()` before generating responses

## License

This project is open source and available under the MIT License.
