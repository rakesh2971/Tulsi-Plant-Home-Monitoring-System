document.addEventListener('DOMContentLoaded', () => {
    const uploadZone = document.getElementById('upload-zone');
    const imageInput = document.getElementById('image-input');
    const imagePreview = document.getElementById('image-preview');
    const form = document.getElementById('prediction-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    const btnText = analyzeBtn.querySelector('span');
    const loader = document.getElementById('loader');

    const badge = document.getElementById('diagnosis-badge');
    const circlePath = document.getElementById('confidence-circle-path');
    const confidenceText = document.getElementById('confidence-text');
    const barChart = document.getElementById('bar-chart');
    
    // XAI Elements
    const xaiSection = document.getElementById('xai-section');
    const xaiDriver = document.getElementById('xai-driver');
    const xaiRationale = document.getElementById('xai-rationale');
    const xaiRecommendation = document.getElementById('xai-recommendation');

    let selectedFile = null;

    // --- Theme Toggle Logic ---
    const themeToggle = document.getElementById('theme-toggle');
    themeToggle.addEventListener('click', () => {
        document.body.classList.toggle('light-theme');
        if (document.body.classList.contains('light-theme')) {
            themeToggle.textContent = '🌙 Dark Mode';
        } else {
            themeToggle.textContent = '☀️ Light Mode';
        }
    });

    // --- Drag and Drop Logic ---
    uploadZone.addEventListener('click', () => imageInput.click());
    
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    imageInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please select a valid image file.');
            return;
        }
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.hidden = false;
        };
        reader.readAsDataURL(file);
    }

    // --- Form Submission Logic ---
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (!selectedFile) {
            alert('Please upload an image of the plant first!');
            return;
        }

        // UI Loading State
        btnText.hidden = true;
        loader.hidden = false;
        analyzeBtn.disabled = true;

        // Build FormData
        const formData = new FormData();
        formData.append('image', selectedFile);
        formData.append('air_temp_c', document.getElementById('air_temp_c').value);
        formData.append('air_humidity_pct', document.getElementById('air_humidity_pct').value);
        formData.append('lux', document.getElementById('lux').value);
        formData.append('soil_moisture_pct', document.getElementById('soil_moisture_pct').value);
        formData.append('soil_temp_c', document.getElementById('soil_temp_c').value);

        try {
            // Send request to FastAPI backend
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();
            
            if (data.status === 'success') {
                updateUI(data);
            } else {
                alert('Error from API: ' + data.message);
            }
        } catch (error) {
            alert('Failed to connect to AI Engine. Is the FastAPI server running?');
            console.error(error);
        } finally {
            // Restore UI State
            btnText.hidden = false;
            loader.hidden = true;
            analyzeBtn.disabled = false;
        }
    });

    // --- UI Update Logic ---
    function updateUI(data) {
        // 1. Primary Diagnosis Badge
        badge.textContent = data.prediction;
        
        // Determine Health Color
        let colorClass = 'status-warning';
        let bgClass = 'bg-warning';
        if (data.prediction.toLowerCase() === 'healthy') {
            colorClass = 'status-healthy';
            bgClass = 'bg-healthy';
        } else if (data.prediction.toLowerCase().includes('risk') || data.prediction.toLowerCase().includes('stress') || data.prediction.toLowerCase().includes('deficiency')) {
            colorClass = 'status-danger';
            bgClass = 'bg-danger';
        }

        badge.className = 'diagnosis-badge ' + colorClass;

        // 2. Confidence Circle Animation
        confidenceText.textContent = Math.round(data.confidence) + '%';
        confidenceText.className = 'percentage ' + colorClass;
        circlePath.className.baseVal = 'circle ' + colorClass;
        
        // SVG circle logic: stroke-dasharray is "value, 100"
        setTimeout(() => {
            circlePath.setAttribute('stroke-dasharray', `${data.confidence}, 100`);
        }, 100);

        // 3. Detailed Probability Bars
        barChart.innerHTML = ''; // Clear old bars
        
        // Sort probabilities highest to lowest
        const entries = Object.entries(data.detailed_probabilities).sort((a, b) => b[1] - a[1]);
        
        entries.forEach(([label, prob]) => {
            const formattedLabel = label.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            
            // Determine bar color
            let barBgClass = 'bg-warning';
            if (label === 'healthy') barBgClass = 'bg-healthy';
            else barBgClass = 'bg-danger';

            const row = document.createElement('div');
            row.className = 'bar-row';
            row.innerHTML = `
                <div class="bar-label">${formattedLabel}</div>
                <div class="bar-track">
                    <div class="bar-fill ${barBgClass}" style="width: 0%"></div>
                </div>
                <div class="bar-value">${prob}%</div>
            `;
            barChart.appendChild(row);

            // Animate width
            setTimeout(() => {
                row.querySelector('.bar-fill').style.width = prob + '%';
            }, 100);
        });
        
        // 4. Update Explainable AI (XAI) Section
        if (data.xai) {
            xaiDriver.textContent = data.xai.primary_driver;
            xaiRationale.textContent = data.xai.rationale;
            xaiRecommendation.textContent = data.xai.recommendation;
            
            // Reveal the XAI section
            xaiSection.hidden = false;
        }
    }
});
