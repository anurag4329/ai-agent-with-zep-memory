# Import necessary libraries
import os
import uuid
import asyncio
from dotenv import load_dotenv
import streamlit as st
from zep_agent import ZepMemoryAgent

# Load environment variables
load_dotenv()

# Define zep as a global variable to be initialized later
zep_agent = None


def initialize_zep_agent(api_key, openai_key):
    """Initialize the Zep agent with the provided API keys."""
    global zep_agent
    try:
        zep_agent = ZepMemoryAgent(
            zep_api_key=api_key,
            openai_api_key=openai_key,
            model="gpt-4o-mini",
            temperature=0.7,
            max_tokens=1000,
            min_fact_rating=0.7
        )
        
        # If we have an existing session, restore it
        if "zep_session_id" in st.session_state and "zep_user_id" in st.session_state:
            zep_agent.current_session_id = st.session_state.zep_session_id
            zep_agent.current_user_id = st.session_state.zep_user_id
        
        return True
    except Exception as e:
        st.error(f"Failed to initialize Zep Agent: {e}")
        return False


def restore_session():
    """Restore session state if it exists."""
    global zep_agent
    if (zep_agent and 
        "zep_session_id" in st.session_state and 
        "zep_user_id" in st.session_state and
        not zep_agent.current_session_id):
        zep_agent.current_session_id = st.session_state.zep_session_id
        zep_agent.current_user_id = st.session_state.zep_user_id


def initialize_session(first_name, last_name):
    """Initialize the session state and Zep connection."""
    # Check if we have a valid Zep agent
    global zep_agent
    if not zep_agent:
        st.error("Zep agent not initialized. Please enter valid API keys.")
        return

    if "zep_session_id" not in st.session_state:
        # Generate unique identifiers
        user_id = f"{first_name.lower()}_{last_name.lower()}_{uuid.uuid4().hex[:8]}"
        session_id = f"chat_session_{uuid.uuid4().hex[:8]}.{uuid.uuid4().hex[:8]}"

        # Streamlit session state
        st.session_state.zep_session_id = session_id
        st.session_state.zep_user_id = user_id
        st.session_state.chat_initialized = False
        st.session_state.messages = []  # Store chat history for display

        try:
            # Create session in Zep
            zep_agent.create_session(
                session_id=session_id,
                user_id=user_id,
                first_name=first_name,
                last_name=last_name
            )

            st.session_state.chat_initialized = True
            st.sidebar.success("Zep user/session initialized successfully.")
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "Welcome! 😊 How can I assist you today?",
                }
            )

        # Handle any exceptions during initialization
        except Exception as e:
            st.error(f"Failed to initialize Zep user/session: {e}")
            st.stop()
    else:
        # Session already exists, just restore it
        restore_session()


async def handle_conversations(prompt):
    """Process user input and generate assistant response."""
    # Check if we have an active session
    if not zep_agent or not zep_agent.current_session_id:
        st.error("No active session. Please initialize a session first.")
        return
    
    # Add user message to display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Store user message in Zep
    zep_agent.add_user_message(prompt)

    # Generate and display response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")

        try:
            # Generate response using the agent's method
            response = await zep_agent.generate_response(
                user_input=prompt,
                user_name="User"
            )

            if not response:
                response = "Sorry, I couldn't generate a response."

            # Display the response
            message_placeholder.markdown(response)

            # Store assistant response in Zep
            zep_agent.add_assistant_message(response)

            # Add assistant response to display history
            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )

        # Handle any exceptions during chat
        except Exception as e:
            error_message = f"Error during chat: {e}"
            st.error(error_message)


def clear_session():
    """Clear the current session and start fresh."""
    if "zep_session_id" in st.session_state and zep_agent:
        try:
            zep_agent.clear_session_memory()
            st.success("Session memory cleared!")
        except Exception as e:
            st.warning(f"Could not clear session memory: {e}")
    
    # Clear Streamlit session state
    keys_to_clear = ["zep_session_id", "zep_user_id", "chat_initialized", "messages"]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    
    st.rerun()


def get_session_summary():
    """Get and display session summary."""
    if "zep_session_id" in st.session_state and zep_agent:
        try:
            summary = zep_agent.get_session_summary()
            if summary:
                st.info(f"Session Summary: {summary}")
            else:
                st.info("No session summary available yet.")
        except Exception as e:
            st.warning(f"Could not retrieve session summary: {e}")


def main():
    """Main application entry point."""
    # Set page configuration
    st.set_page_config(
        page_title="OpenAI Agent with Zep Memory",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Create a layout with columns for title and clear button
    col1, col2 = st.columns([5, 1])
    with col1:
        st.title("🤖 OpenAI Agent with Zep Memory")
        powered_by_html = """
    <div style='display: flex; align-items: center; gap: 10px; margin-top: 5px;'>
        <span style='font-size: 20px; color: #666;'>Powered by</span>
        <img src="https://files.buildwithfern.com/zep.docs.buildwithfern.com/2025-04-23T01:17:51.789Z/logo/zep-name-logo-pink.svg" width="100"> 
        <span style='font-size: 20px; color: #666;'>and</span>
        <img src="https://upload.wikimedia.org/wikipedia/commons/4/4d/OpenAI_Logo.svg" width="80">
    </div>
        """
        st.markdown(powered_by_html, unsafe_allow_html=True)

    # Clear chat history button
    with col2:
        if st.button("Clear ↺"):
            clear_session()

    # Sidebar for API keys, user information and controls
    with st.sidebar:
        # API Keys input section
        zep_logo_html = """
        <div style='display: flex; align-items: center; gap: 10px; margin-top: 5px;'>
            <img src="https://files.buildwithfern.com/zep.docs.buildwithfern.com/2025-04-23T01:17:51.789Z/logo/zep-name-logo-pink.svg" width="100"> 
            <span style='font-size: 23px; color: #FFF; line-height: 1; display: flex; align-items: center; margin: 0;'>Configuration 🔑</span>
        </div>
        """
        st.markdown(zep_logo_html, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("[Get your Zep API key](https://www.getzep.com/)", unsafe_allow_html=True)
        st.markdown("[Get your OpenAI API key](https://platform.openai.com/api-keys)", unsafe_allow_html=True)

        # Use session state to persist API keys
        if "zep_api_key" not in st.session_state:
            st.session_state.zep_api_key = os.getenv("ZEP_API_KEY", "")
        if "openai_api_key" not in st.session_state:
            st.session_state.openai_api_key = os.getenv("OPENAI_API_KEY", "")

        zep_api_key = st.text_input(
            "Zep API Key",
            type="password",
            value=st.session_state.zep_api_key,
            help="Enter your Zep API key. This is required to use memory features.",
        )

        openai_api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.openai_api_key,
            help="Enter your OpenAI API key. This is required for the AI agent.",
        )

        # Initialize Zep agent when both API keys are provided
        if zep_api_key and openai_api_key:
            # Only initialize if the keys have changed or agent is None
            if (zep_api_key != st.session_state.zep_api_key or 
                openai_api_key != st.session_state.openai_api_key or 
                zep_agent is None):
                if initialize_zep_agent(zep_api_key, openai_api_key):
                    st.session_state.zep_api_key = zep_api_key
                    st.session_state.openai_api_key = openai_api_key
                    st.success("✅ Zep agent initialized successfully")
                else:
                    st.error("❌ Failed to initialize Zep agent with provided keys")
        else:
            st.warning("Please enter both API keys to continue!")

        # Only show user info section if Zep agent is initialized
        if zep_agent is not None:
            st.divider()
            st.header("👤 User Information")
            first_name = st.text_input("First Name", key="first_name")
            last_name = st.text_input("Last Name", key="last_name")

            if st.button("Initialize Session ✅"):
                if not first_name or not last_name:
                    st.warning("Please enter both first and last name")
                else:
                    initialize_session(first_name, last_name)

            # Show session info if initialized
            if "zep_session_id" in st.session_state:
                st.divider()
                st.subheader("Session Details 🔽")
                st.info(f"Session ID: {st.session_state.zep_session_id[:8]}...")
                st.info(f"User ID: {st.session_state.zep_user_id}")
                
                # Session controls
                col1, col2 = st.columns(2)
                with col2:
                    if st.button("🗑️ Clear Memory"):
                        clear_session()

    # Main chat interface
    if st.session_state.get("chat_initialized", False):
        # Restore session if needed
        restore_session()
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Handle user input
        if prompt := st.chat_input("How can I help you today?"):
            if not st.session_state.chat_initialized:
                st.error("Chat not initialized yet. Try again.")
                return

            # Run the async function
            asyncio.run(handle_conversations(prompt))
    else:
        if zep_agent is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            st.info(
                "Please enter your name and initialize a session to begin chatting 💬"
            )


# Run the Streamlit app
if __name__ == "__main__":
    main()
