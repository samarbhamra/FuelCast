# Add FuelCast to GitHub

Follow these steps in your terminal (from the FuelCast folder).

## 1. Initialize Git and make the first commit

```bash
cd /Users/samar/Desktop/Side-Projects/FuelCast

git init
git add .
git commit -m "Initial commit: FuelCast regional gas price forecasting platform"
```

## 2. Create a new repository on GitHub

1. Go to [github.com/new](https://github.com/new).
2. **Repository name:** `FuelCast` (or whatever you prefer).
3. **Description (optional):** `Regional gas price forecasting platform — Python, PostgreSQL, ARIMA, XGBoost, Streamlit`
4. Choose **Public**.
5. **Do not** check "Add a README" (you already have one).
6. Click **Create repository**.

## 3. Connect your local repo and push

GitHub will show you commands; use these (replace `YOUR_USERNAME` with your GitHub username):

```bash
git remote add origin https://github.com/YOUR_USERNAME/FuelCast.git
git branch -M main
git push -u origin main
```

If you use SSH instead:

```bash
git remote add origin git@github.com:YOUR_USERNAME/FuelCast.git
git branch -M main
git push -u origin main
```

## 4. Optional: add a LICENSE

On GitHub: **Add file → Create new file** → name it `LICENSE` → choose a license (e.g. MIT) → Commit.

---

**Note:** `.gitignore` already excludes `venv/`, `.env`, `data/*.csv`, and `models/*.pkl`, so they won’t be pushed.
