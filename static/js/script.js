document.querySelector('form').addEventListener('submit', function() {
    const btn = document.querySelector('button');
    btn.innerHTML = "AI is thinking...";
    btn.style.opacity = "0.7";
    btn.disabled = true;
});