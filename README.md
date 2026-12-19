# 量化資產配置平台

結合風險輪廓評估、Black–Litterman 貝氏觀點、MPT 最佳化與門檻式再平衡回測的 Streamlit 互動應用。

## 專案結構
- `app.py`：Streamlit 前端互動介面、參數防呆、資產名稱快取解析、白話建議書與 `.txt`/`.csv` 匯出
- `engine.py`：風險輪廓評分、最佳化求解、Black–Litterman 後驗推論、再平衡與壓力回測引擎
- `integrated_robo_advisor_results.png`：前期實驗或靜態輸出參考圖

## 啟動方式
```bash
pip install -r requirements.txt
streamlit run app.py