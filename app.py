import os
import re
import io
import json
import glob
import zipfile
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load variables from .env file
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# --- Local Storage Setup ---
HISTORY_DIR = "history"
if not os.path.exists(HISTORY_DIR):
    os.makedirs(HISTORY_DIR)

def get_chat_list():
    """Scans the history directory and builds an organized list of chats with dynamic titles."""
    files = sorted(glob.glob(os.path.join(HISTORY_DIR, "*.json")), reverse=True)
    chat_list = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as file:
                data = json.load(file)
                title = "Empty Conversation"
                for msg in data:
                    if msg["role"] == "user":
                        title = msg["content"][:28] + "..." if len(msg["content"]) > 28 else msg["content"]
                        break
                chat_list.append({"filename": os.path.basename(f), "title": title})
        except Exception:
            pass
    return chat_list

def save_current_chat():
    """Saves the active session state messages out to the current JSON file."""
    if st.session_state.get("current_chat_file") and st.session_state.get("messages"):
        filepath = os.path.join(HISTORY_DIR, st.session_state.current_chat_file)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(st.session_state.messages, f, indent=4)

# --- Page Configuration ---
st.set_page_config(page_title="My Own LLM", page_icon="🤖", layout="wide")

st.title("🤖 My Own LLM")
st.markdown("Generates full-scale nested file trees, handles token overflows, and tracks history locally.")

# --- Session State Memory Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system", 
            "content": (
                "You are an expert frontend enterprise architect. You are building complex multi-file projects "
                "(like Angular apps) that require deep directory hierarchies.\n\n"
                "CRITICAL REQUIREMENT: For EVERY single code block you output, you must explicitly declare its target "
                "relative file path inside the block's very first line. Use the correct comment format matching the language:\n"
                "- TypeScript/JavaScript/SCSS: // FILENAME: src/app/components/sidebar/sidebar.component.ts\n"
                "- HTML: \n"
                "- JSON/Configuration: // FILENAME: angular.json\n\n"
                "Ensure files are organized into complete, valid project structures. Do not skip components or leave paths unfinished."
            )
        }
    ]
if "current_chat_file" not in st.session_state:
    st.session_state.current_chat_file = None

# --- Sidebar ---
with st.sidebar:
    st.header("Workspace Engine")
    if HF_TOKEN:
        st.success("🔒 Authenticated via `.env`")
    else:
        st.error("❌ Missing `HF_TOKEN` in `.env` file!")
        st.stop()
        
    st.divider()
    
    if st.button("➕ New Chat", use_container_width=True, type="secondary"):
        st.session_state.messages = [st.session_state.messages[0]]
        st.session_state.current_chat_file = None
        st.rerun()
    
    st.divider()
    
    model_choice = st.selectbox(
        "Active Model:",
        options=[
            "Qwen/Qwen2.5-Coder-32B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "deepseek-ai/DeepSeek-V4-Pro"
        ],
        help="Switch models on the fly if you hit rate limits."
    )
    
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    
    st.divider()
    
    st.markdown("### 💬 Recent Chats")
    saved_chats = get_chat_list()
    
    if not saved_chats:
        st.caption("No past conversations found.")
    else:
        for chat in saved_chats:
            is_active = (st.session_state.current_chat_file == chat["filename"])
            btn_label = f"▶️ {chat['title']}" if is_active else chat["title"]
            
            if st.button(btn_label, key=chat["filename"], use_container_width=True):
                with open(os.path.join(HISTORY_DIR, chat["filename"]), "r", encoding="utf-8") as f:
                    st.session_state.messages = json.load(f)
                st.session_state.current_chat_file = chat["filename"]
                st.rerun()

# --- Helper: Extract Code Blocks for File Creation ---
def render_response_with_artifacts(text, message_index=""):
    """
    Parses response text for markdown code blocks, extracts structured 
    hierarchical nested file paths, and builds matching folder directories inside ZIPs.
    """
    code_block_pattern = re.compile(r"```(\w*)\n([\s\S]*?)```")
    
    last_idx = 0
    block_counter = 1
    extracted_files = [] 
    
    for match in code_block_pattern.finditer(text):
        start, end = match.span()
        if start > last_idx:
            st.markdown(text[last_idx:start])
        
        lang = match.group(1) or "txt"
        code_content = match.group(2).strip()
        
        # Display code block on UI
        st.code(code_content, language=lang)
        
        # UNIVERSAL PATH EXTRACTION REGEX
        first_line = code_content.split('\n')[0] if code_content else ""
        filename_match = re.search(r'(?:filename|file|path):\s*([\w./-]+)', first_line, re.IGNORECASE)
        
        if filename_match:
            generated_filename = filename_match.group(1).strip()
        else:
            ext_mapping = {"python": "py", "javascript": "js", "typescript": "ts", "html": "html", "css": "css", "scss": "scss", "json": "json", "bash": "sh"}
            file_ext = ext_mapping.get(lang.lower(), lang if lang else "txt")
            generated_filename = f"generated_artifact_{block_counter}.{file_ext}"
        
        extracted_files.append((generated_filename, code_content))
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.caption(f"📦 **Path Target mapped:** `{generated_filename}`")
        with col2:
            st.download_button(
                label="📥 Download File",
                data=code_content,
                file_name=os.path.basename(generated_filename),
                mime="text/plain",
                key=f"dl_{message_index}_{start}_{end}", 
                use_container_width=True
            )
            
        st.divider()
        block_counter += 1
        last_idx = end
        
    if last_idx < len(text):
        st.markdown(text[last_idx:])
        
    # ZIP BUILDER WITH SUBFOLDER STRUCTURE PRESERVATION
    if len(extracted_files) > 0:
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for fname, fdata in extracted_files:
                normalized_path = os.path.normpath(fname).replace("\\", "/")
                zip_file.writestr(f"student-dashboard/{normalized_path}", fdata)
                
        st.download_button(
            label="🗜️ Download Complete Structured Project (.ZIP)",
            data=zip_buffer.getvalue(),
            file_name="student_dashboard_project.zip",
            mime="application/zip",
            key=f"zip_{message_index}",
            type="primary",
            use_container_width=True
        )

# Render historical messages
for idx, message in enumerate(st.session_state.messages):
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_response_with_artifacts(message["content"], message_index=str(idx))
            else:
                st.markdown(message["content"])

# --- Generation Engine ---
if prompt := st.chat_input("Ask for a script or a full multi-file project..."):
    
    if st.session_state.current_chat_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.current_chat_file = f"chat_{timestamp}.json"

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    save_current_chat()

    client = InferenceClient(model=model_choice, token=HF_TOKEN)

    MAX_HISTORY = 6 
    if len(st.session_state.messages) > (MAX_HISTORY + 1):
        payload_messages = [st.session_state.messages[0]] + st.session_state.messages[-MAX_HISTORY:]
    else:
        payload_messages = list(st.session_state.messages)

    with st.chat_message("assistant"):
        with st.spinner(f"Processing logic via {model_choice.split('/')[-1]}..."):
            try:
                placeholder = st.empty()
                full_response = ""
                
                max_auto_loops = 4  
                current_loop = 0
                is_finished = False
                
                while current_loop < max_auto_loops and not is_finished:
                    current_loop += 1
                    
                    stream = client.chat_completion(
                        messages=payload_messages,
                        max_tokens=12000, 
                        temperature=temperature,
                        stream=True
                    )
                    
                    stop_reason = None
                    chunk_text = ""
                    
                    for chunk in stream:
                        # SAFE GUARD CHECK: Ensure chunks contain choices array info
                        if not chunk.choices:
                            continue
                            
                        delta = chunk.choices[0].delta.content
                        if delta is not None:
                            full_response += delta
                            chunk_text += delta
                            placeholder.markdown(full_response + "▌")
                        
                        if chunk.choices[0].finish_reason is not None:
                            stop_reason = chunk.choices[0].finish_reason
                    
                    if stop_reason == "length":
                        st.toast(f"Token limit reached (Loop {current_loop}/{max_auto_loops}). Continuing file-tree build...", icon="⏳")
                        
                        payload_messages.append({"role": "assistant", "content": chunk_text})
                        payload_messages.append({
                            "role": "user", 
                            "content": (
                                "You ran out of output token space. Continue writing your response EXACTLY where you "
                                "were cut off. Do not describe what you are doing, do not wrap your continuation in general "
                                "prose context, simply continue typing the code structure seamlessly from that precise byte."
                            )
                        })
                    else:
                        is_finished = True
                
                placeholder.empty()
                
                new_msg_idx = len(st.session_state.messages)
                render_response_with_artifacts(full_response, message_index=str(new_msg_idx))
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                save_current_chat()
                st.rerun()
                
            except Exception as e:
                st.error(f"Inference Error: {e}")