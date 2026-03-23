document.addEventListener("DOMContentLoaded", () => {
    const chatForm = document.getElementById("chat-form");
    const userInput = document.getElementById("user-input");
    const chatBox = document.getElementById("chat-box");
    
    // Auto-focus input
    userInput.focus();
    
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const message = userInput.value.trim();
        if (!message) return;
        
        // Add User Message
        appendMessage(message, "user");
        userInput.value = "";
        
        // Show Loading
        const loadingId = showLoading();
        
        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message })
            });
            
            removeLoading(loadingId);
            
            if (response.ok) {
                // Streaming Response Reader
                const reader = response.body.getReader();
                const decoder = new TextDecoder("utf-8");
                let fullText = "";
                
                // Create an empty AI message bubble container
                const contentBody = appendMessage("", "ai", true);
                
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    
                    const chunk = decoder.decode(value, { stream: true });
                    fullText += chunk;
                    
                    // Simple markdown parsing and realtime UI update
                    let formattedText = fullText
                        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                        .replace(/\n/g, '<br/>');
                        
                    contentBody.innerHTML = formattedText;
                    scrollToBottom();
                }
            } else {
                appendMessage("System Error: Could not reach the FIU reasoning engine.", "ai");
            }
        } catch (error) {
            removeLoading(loadingId);
            appendMessage("Network Error: Connection to backend failed.", "ai");
        }
        
        userInput.focus();
    });
    
    function appendMessage(text, sender, isStreaming = false) {
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("message", `${sender}-message`);
        
        const avatar = document.createElement("div");
        avatar.classList.add("avatar", `${sender}-avatar`);
        avatar.textContent = sender === "user" ? "ME" : "FIU";
        
        const content = document.createElement("div");
        content.classList.add("message-content");
        
        if (!isStreaming) {
            let formattedText = text
                .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                .replace(/\n/g, '<br/>');
            content.innerHTML = formattedText;
        }
        
        msgDiv.appendChild(avatar);
        msgDiv.appendChild(content);
        
        chatBox.appendChild(msgDiv);
        scrollToBottom();
        
        return content;
    }
    
    function showLoading() {
        const id = "loading-" + Date.now();
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("message", "ai-message");
        msgDiv.id = id;
        
        const avatar = document.createElement("div");
        avatar.classList.add("avatar", "ai-avatar");
        avatar.textContent = "FIU";
        
        const content = document.createElement("div");
        content.classList.add("message-content");
        
        const loadingIndicator = document.createElement("div");
        loadingIndicator.classList.add("loading-indicator");
        for (let i = 0; i < 3; i++) {
            const dot = document.createElement("div");
            dot.classList.add("dot");
            loadingIndicator.appendChild(dot);
        }
        
        content.appendChild(loadingIndicator);
        msgDiv.appendChild(avatar);
        msgDiv.appendChild(content);
        
        chatBox.appendChild(msgDiv);
        scrollToBottom();
        
        return id;
    }
    
    function removeLoading(id) {
        const element = document.getElementById(id);
        if (element) {
            element.remove();
        }
    }
    
    function scrollToBottom() {
        chatBox.scrollTop = chatBox.scrollHeight;
    }
});
