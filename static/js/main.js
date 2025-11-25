document.addEventListener('DOMContentLoaded', function () {
    const analyzeBtn = document.getElementById('analyzeBtn');
    const trainBtn = document.getElementById('trainBtn');
    const tickerInput = document.getElementById('tickerInput');
    const trainTickerInput = document.getElementById('trainTickerInput');
    const loading = document.getElementById('loading');
    const resultSection = document.getElementById('resultSection');

    let stockChart = null;
    let rsiChart = null;
    let macdChart = null;
    let volumeChart = null;
    let evaluationChart = null;

    // Xử lý nút Phân tích
    analyzeBtn.addEventListener('click', async function () {
        const ticker = tickerInput.value.toUpperCase().trim();
        if (!ticker) {
            alert('Vui lòng nhập mã cổ phiếu!');
            return;
        }

        showLoading(true);
        resultSection.classList.add('d-none');

        try {
            // 1. Gọi API lấy dữ liệu lịch sử & chỉ báo
            const historyResponse = await fetch(`/api/history?ticker=${ticker}`);
            const historyData = await historyResponse.json();

            if (!historyData.success) {
                throw new Error(historyData.error || 'Lỗi khi tải dữ liệu lịch sử');
            }

            // 2. Gọi API dự báo
            const date = document.getElementById('dateInput').value;
            const predictResponse = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ticker: ticker, date: date })
            });
            const predictData = await predictResponse.json();

            if (!predictData.success) {
                // Chỉ hỏi train nếu lỗi là "Chưa có model"
                if (predictData.error && predictData.error.includes("Chưa có model")) {
                    if (confirm(`Chưa có mô hình cho ${ticker}. Bạn có muốn huấn luyện ngay không?`)) {
                        await trainModel(ticker);
                        analyzeBtn.click();
                        return;
                    }
                } else {
                    // Các lỗi khác (không đủ dữ liệu, lỗi hệ thống...) thì hiển thị alert
                    alert(`Lỗi: ${predictData.error}`);
                }
                return; // Dừng lại, không throw Error nữa để tránh alert 2 lần
            }

            // 3. Hiển thị kết quả
            displayResult(predictData, historyData);

        } catch (error) {
            alert(error.message);
        } finally {
            showLoading(false);
        }
    });

    // Xử lý nút Huấn luyện (Now in Tab 2)
    trainBtn.addEventListener('click', async function () {
        const ticker = trainTickerInput.value.toUpperCase().trim();
        if (!ticker) {
            alert('Vui lòng nhập mã cổ phiếu để huấn luyện!');
            return;
        }
        if (confirm(`Bắt đầu huấn luyện mô hình cho ${ticker}? Quá trình này có thể mất vài phút.`)) {
            await trainModel(ticker);
        }
    });

    async function trainModel(ticker) {
        showLoading(true);
        try {
            const response = await fetch('/api/train', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ticker: ticker })
            });
            const data = await response.json();

            if (data.success) {
                // Hiển thị thông tin dữ liệu & kết quả
                const infoSection = document.getElementById('trainingInfo');
                infoSection.classList.remove('d-none');

                // Data Info
                if (data.data_info) {
                    document.getElementById('info-total-rows').innerText = data.data_info.total_rows;
                    document.getElementById('info-start-date').innerText = data.data_info.start_date;
                    document.getElementById('info-end-date').innerText = data.data_info.end_date;
                }

                // Training Results
                document.getElementById('info-train-acc').innerText = (data.accuracy * 100).toFixed(2) + '%';
                document.getElementById('info-test-acc').innerText = (data.val_accuracy * 100).toFixed(2) + '%';

                alert(`Huấn luyện thành công! Độ chính xác Test: ${(data.val_accuracy * 100).toFixed(2)}%`);

                if (data.evaluation) {
                    renderEvaluationChart(data.evaluation);
                }
            } else {
                // Kiểm tra xem có phải lỗi thiếu dữ liệu không
                if (data.error && data.error.includes('Không tìm thấy dữ liệu')) {
                    // Hỏi user có muốn tải dữ liệu về không
                    if (confirm(`Chưa có dữ liệu cho ${ticker}. Bạn có muốn tải dữ liệu từ vnstock về không?\n\n(Quá trình tải có thể mất 10-30 giây)`)) {
                        showLoading(true);
                        // Gọi API download
                        try {
                            const downloadResp = await fetch('/api/download_data', {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify({ ticker: ticker })
                            });
                            const downloadData = await downloadResp.json();

                            if (downloadData.success) {
                                alert(`✓ Đã tải thành công ${downloadData.total_rows} dòng dữ liệu!\n\nBắt đầu huấn luyện...`);
                                // Sau khi tải xong, train luôn
                                await trainModel(ticker);
                                return; // Thoát để không hiển thị alert lỗi
                            } else {
                                alert(`✗ Lỗi khi tải dữ liệu: ${downloadData.error}`);
                            }
                        } catch (err) {
                            alert('✗ Lỗi kết nối khi tải dữ liệu');
                        }
                    }
                } else {
                    alert(`Lỗi: ${data.error}`);
                }
            }
        } catch (error) {
            alert('Lỗi kết nối đến server');
        } finally {
            showLoading(false);
        }
    }

    function displayResult(predictData, historyData) {
        resultSection.classList.remove('d-none');

        // Hiển thị Text Dự báo
        const predText = document.getElementById('predictionText');
        const confBar = document.getElementById('confidenceBar');
        const actualSection = document.getElementById('actualResultSection');
        const actualText = document.getElementById('actualText');
        const predTitle = document.getElementById('predictionTitle');

        // Cập nhật tiêu đề
        if (predictData.date) {
            predTitle.innerText = `Dự báo ngày ${predictData.date}`;
        } else {
            predTitle.innerText = 'Xu hướng ngày mai';
        }

        predText.innerText = predictData.prediction;
        if (predictData.prediction === 'TĂNG') {
            predText.className = 'display-4 fw-bold mb-3 prediction-up';
            confBar.className = 'progress-bar bg-success';
        } else {
            predText.className = 'display-4 fw-bold mb-3 prediction-down';
            confBar.className = 'progress-bar bg-danger';
        }

        // Hiển thị kết quả thực tế (nếu có)
        if (predictData.actual) {
            actualSection.classList.remove('d-none');
            actualText.innerText = predictData.actual;
            if (predictData.actual === predictData.prediction) {
                actualText.className = 'fw-bold text-success';
                actualText.innerHTML += ' <i class="fas fa-check-circle"></i> (Đúng)';
            } else {
                actualText.className = 'fw-bold text-danger';
                actualText.innerHTML += ' <i class="fas fa-times-circle"></i> (Sai)';
            }
        } else {
            actualSection.classList.add('d-none');
        }

        const confPercent = Math.round(predictData.confidence * 100);
        confBar.style.width = `${confPercent}%`;
        confBar.innerText = `${confPercent}%`;

        // Hiển thị Phân tích ý nghĩa (New Layout)
        if (historyData.analysis) {
            document.getElementById('analysis-trend').innerHTML = historyData.analysis.trend || 'Không có dữ liệu';
            document.getElementById('analysis-bollinger').innerHTML = historyData.analysis.bollinger || 'Không có dữ liệu';
            document.getElementById('analysis-rsi').innerHTML = historyData.analysis.rsi || 'Không có dữ liệu';
            document.getElementById('analysis-macd').innerHTML = historyData.analysis.macd || 'Không có dữ liệu';
            document.getElementById('analysis-volume').innerHTML = historyData.analysis.volume || 'Không có dữ liệu';
        }

        // Vẽ biểu đồ
        renderMainChart(historyData);
        renderRSIChart(historyData);
        renderMACDChart(historyData);
        renderVolumeChart(historyData);
    }

    function renderMainChart(data) {
        const ctx = document.getElementById('stockChart').getContext('2d');
        if (stockChart) stockChart.destroy();

        // Chuẩn bị dữ liệu nến
        const candlestickData = data.dates.map((date, index) => ({
            x: new Date(date).valueOf(), // Timestamp cho adapter date-fns
            o: data.opens[index],
            h: data.highs[index],
            l: data.lows[index],
            c: data.closes[index]
        }));

        // Chuẩn bị dữ liệu line (SMA, BB) cần map sang timestamp tương ứng
        const mapToTime = (values) => values.map((v, i) => ({ x: new Date(data.dates[i]).valueOf(), y: v }));

        stockChart = new Chart(ctx, {
            type: 'candlestick',
            data: {
                datasets: [
                    {
                        label: 'Giá Cổ Phiếu',
                        data: candlestickData,
                        color: {
                            up: '#00C853', // Xanh lá đậm
                            down: '#D50000', // Đỏ đậm
                            unchanged: '#999',
                        },
                        order: 1
                    },
                    {
                        type: 'line',
                        label: 'SMA 20',
                        data: mapToTime(data.sma20),
                        borderColor: '#ffc107',
                        borderWidth: 1.5,
                        pointRadius: 0,
                        order: 2
                    },
                    {
                        type: 'line',
                        label: 'SMA 50',
                        data: mapToTime(data.sma50),
                        borderColor: '#fd7e14',
                        borderWidth: 1.5,
                        pointRadius: 0,
                        order: 3
                    },
                    {
                        type: 'line',
                        label: 'Bollinger Upper',
                        data: mapToTime(data.bb_upper),
                        borderColor: 'rgba(108, 117, 125, 0.3)',
                        borderWidth: 1,
                        pointRadius: 0,
                        order: 4
                    },
                    {
                        type: 'line',
                        label: 'Bollinger Lower',
                        data: mapToTime(data.bb_lower),
                        borderColor: 'rgba(108, 117, 125, 0.3)',
                        borderWidth: 1,
                        pointRadius: 0,
                        order: 4
                    },
                    {
                        type: 'line',
                        label: 'EMA 12',
                        data: mapToTime(data.ema12),
                        borderColor: '#0dcaf0', // Cyan
                        borderWidth: 1,
                        pointRadius: 0,
                        order: 5,
                        hidden: true // Ẩn mặc định cho đỡ rối
                    },
                    {
                        type: 'line',
                        label: 'EMA 26',
                        data: mapToTime(data.ema26),
                        borderColor: '#6610f2', // Purple
                        borderWidth: 1,
                        pointRadius: 0,
                        order: 5,
                        hidden: true
                    }
                ]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: { position: 'top' }
                },
                scales: {
                    x: {
                        type: 'time',
                        time: {
                            unit: 'day'
                        }
                    },
                    y: {
                        beginAtZero: false
                    }
                }
            }
        });
    }

    function renderVolumeChart(data) {
        const ctx = document.getElementById('volumeChart').getContext('2d');
        if (volumeChart) volumeChart.destroy();

        volumeChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.dates,
                datasets: [
                    {
                        label: 'Khối lượng (Volume)',
                        data: data.volumes,
                        backgroundColor: data.closes.map((c, i) => {
                            // Xanh nếu giá tăng so với mở cửa, Đỏ nếu giảm
                            return c >= data.opens[i] ? 'rgba(0, 200, 83, 0.5)' : 'rgba(213, 0, 0, 0.5)';
                        }),
                        borderColor: data.closes.map((c, i) => {
                            return c >= data.opens[i] ? '#00C853' : '#D50000';
                        }),
                        borderWidth: 1,
                        order: 2
                    },
                    {
                        type: 'line',
                        label: 'Volume SMA 20',
                        data: data.vol_sma20,
                        borderColor: '#ffc107',
                        borderWidth: 2,
                        pointRadius: 0,
                        order: 1
                    }
                ]
            },
            options: {
                responsive: true,
                interaction: { mode: 'index', intersect: false },
                scales: { y: { beginAtZero: true } }
            }
        });
    }

    function renderRSIChart(data) {
        const ctx = document.getElementById('rsiChart').getContext('2d');
        if (rsiChart) rsiChart.destroy();

        rsiChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.dates,
                datasets: [{
                    label: 'RSI (14)',
                    data: data.rsi,
                    borderColor: '#0dcaf0', // Info Cyan
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: false
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    annotation: {
                        annotations: {
                            line70: {
                                type: 'line', yMin: 70, yMax: 70, borderColor: 'red', borderWidth: 1, borderDash: [2, 2]
                            },
                            line30: {
                                type: 'line', yMin: 30, yMax: 30, borderColor: 'green', borderWidth: 1, borderDash: [2, 2]
                            }
                        }
                    }
                },
                scales: {
                    y: { min: 0, max: 100 }
                }
            }
        });
    }

    function renderMACDChart(data) {
        const ctx = document.getElementById('macdChart').getContext('2d');
        if (macdChart) macdChart.destroy();

        macdChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.dates,
                datasets: [
                    {
                        type: 'line',
                        label: 'MACD',
                        data: data.macd,
                        borderColor: '#0d6efd',
                        borderWidth: 2,
                        pointRadius: 0
                    },
                    {
                        type: 'line',
                        label: 'Signal',
                        data: data.macd_signal,
                        borderColor: '#dc3545', // Red
                        borderWidth: 2,
                        pointRadius: 0
                    },
                    {
                        type: 'bar',
                        label: 'Histogram',
                        data: data.macd.map((v, i) => v - data.macd_signal[i]),
                        backgroundColor: (context) => {
                            const value = context.raw;
                            return value >= 0 ? 'rgba(25, 135, 84, 0.5)' : 'rgba(220, 53, 69, 0.5)';
                        }
                    }
                ]
            },
            options: {
                responsive: true,
                interaction: { mode: 'index', intersect: false },
                scales: { y: { beginAtZero: false } }
            }
        });
    }

    function renderEvaluationChart(data) {
        const ctx = document.getElementById('evaluationChart').getContext('2d');
        if (evaluationChart) evaluationChart.destroy();

        evaluationChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.dates,
                datasets: [
                    {
                        label: 'Thực tế (Target)',
                        data: data.actual,
                        borderColor: '#198754', // Green for Truth
                        backgroundColor: 'transparent',
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false,
                        stepped: true
                    },
                    {
                        label: 'Dự báo (Predicted)',
                        data: data.predicted,
                        borderColor: '#0d6efd', // Blue for Prediction
                        borderWidth: 2.5,
                        pointRadius: 0,
                        tension: 0.4
                    }
                ]
            },
            options: {
                responsive: true,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    y: {
                        min: 0, max: 1,
                        title: { display: true, text: 'Xác suất Tăng' }
                    }
                },
                plugins: {
                    annotation: {
                        annotations: {
                            line50: {
                                type: 'line', yMin: 0.5, yMax: 0.5, borderColor: 'red', borderWidth: 1, borderDash: [5, 5],
                                label: { content: 'Ngưỡng 0.5', enabled: true }
                            }
                        }
                    }
                }
            }
        });
    }

    function showLoading(isLoading) {
        if (isLoading) {
            loading.classList.remove('d-none');
            analyzeBtn.disabled = true;
        } else {
            loading.classList.add('d-none');
            analyzeBtn.disabled = false;
        }
    }
});
