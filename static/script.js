// Gender Detection Web Application JavaScript

document.addEventListener('DOMContentLoaded', function() {
    const uploadBox = document.getElementById('uploadBox');
    const fileInput = document.getElementById('fileInput');
    const predictBtn = document.getElementById('predictBtn');
    const loadingDiv = document.getElementById('loading');
    const resultsDiv = document.getElementById('results');
    const errorDiv = document.getElementById('error');

    // Handle file selection via upload box click
    if (uploadBox) {
        uploadBox.addEventListener('click', function() {
            fileInput.click();
        });

        // Handle drag and drop
        uploadBox.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadBox.style.backgroundColor = '#f0f4ff';
        });

        uploadBox.addEventListener('dragleave', function() {
            uploadBox.style.backgroundColor = 'white';
        });

        uploadBox.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadBox.style.backgroundColor = 'white';
            
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                fileInput.files = files;
                displayFileName(files[0].name);
            }
        });
    }

    // Handle file input change
    if (fileInput) {
        fileInput.addEventListener('change', function() {
            if (this.files.length > 0) {
                displayFileName(this.files[0].name);
            }
        });
    }

    // Handle prediction
    if (predictBtn) {
        predictBtn.addEventListener('click', function() {
            if (!fileInput || fileInput.files.length === 0) {
                showError('Please select an image first');
                return;
            }

            const formData = new FormData();
            formData.append('image', fileInput.files[0]);

            showLoading(true);
            hideError();

            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                showLoading(false);
                if (data.error) {
                    showError(data.error);
                } else {
                    displayResults(data);
                }
            })
            .catch(error => {
                showLoading(false);
                showError('Error: ' + error.message);
            });
        });
    }
});

function displayFileName(fileName) {
    const uploadText = document.querySelector('.upload-text');
    if (uploadText) {
        uploadText.textContent = 'Selected: ' + fileName;
    }
}

function displayResults(data) {
    const resultsDiv = document.getElementById('results');
    const resultsContent = document.getElementById('resultsContent');
    
    if (resultsContent) {
        resultsContent.innerHTML = `
            <div class="result-item">
                <span class="label">Detected Gender:</span>
                <span class="value">${data.gender}</span>
            </div>
            <div class="result-item">
                <span class="label">Confidence:</span>
                <span class="value">${(data.confidence * 100).toFixed(2)}%</span>
            </div>
        `;
    }
    
    if (resultsDiv) {
        resultsDiv.classList.add('show');
    }
}

function showLoading(show) {
    const loadingDiv = document.getElementById('loading');
    if (loadingDiv) {
        if (show) {
            loadingDiv.style.display = 'block';
        } else {
            loadingDiv.style.display = 'none';
        }
    }
}

function showError(message) {
    const errorDiv = document.getElementById('error');
    if (errorDiv) {
        errorDiv.textContent = message;
        errorDiv.classList.add('show');
    }
}

function hideError() {
    const errorDiv = document.getElementById('error');
    if (errorDiv) {
        errorDiv.classList.remove('show');
    }
}
