# White Wine Quality Classifier

A Streamlit web app that predicts white wine quality from 11 chemical attributes. It compares five models: Logistic Regression, K-Nearest Neighbors, Support Vector Machine, Random Forest and Extra Trees.

**Live app:** https://mingchuan-ml-assignment-2-akfi7tsgszzlafy8ufhquo.streamlit.app/

## Files

| File | Purpose |
|---|---|
| `app.py` | Source code of the web app |
| `requirements.txt` | Python packages the app needs |
| `winequality-white.csv` | Dataset, read by `app.py` |

All three files must be in the same folder.

## Step 1: Run the app locally

Test the app before deploying it. These commands are for Debian or Ubuntu.

1. Install the virtual environment tool:

   ```bash
   sudo apt update && sudo apt install python3-venv
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv ~/wine-env
   source ~/wine-env/bin/activate
   ```

3. Open the project folder, then install the packages:

   ```bash
   cd path/to/project
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open http://localhost:8501 and check all three tabs. Press `Ctrl+C` in the terminal to stop the app.

## Step 2: Upload the code to GitHub

1. Sign in at https://github.com, click **+** at the top right, then **New repository**.
2. Enter a repository name, such as `MingChuan-ML-Assignment-2`.
3. Select **Public**. Leave the README, .gitignore and license options off so the repository starts empty.
4. Click **Create repository**.
5. In the project folder, create a local repository and commit the files:

   ```bash
   git init
   git add app.py requirements.txt winequality-white.csv README.md
   git commit -m "first commit"
   git branch -M master
   ```

6. Connect it to GitHub and push, replacing the username and repository name with your own:

   ```bash
   git remote add origin https://github.com/HanstonH/MingChuan-ML-Assignment-2.git
   git push -u origin master
   ```

   If Git asks for a password, enter a personal access token. GitHub does not accept account passwords here. Create a token under **Settings > Developer settings > Personal access tokens**, with write access to the repository.

7. Refresh the repository page and check that all the files are there.

## Step 3: Deploy on Streamlit Community Cloud

GitHub stores the code but does not run it. GitHub Pages only serves static files, so it shows a 404 error for this project. Streamlit Community Cloud runs the Python code.

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Allow Streamlit to access your GitHub repositories when asked.
3. Click **Create app** and choose to deploy an app from GitHub.
4. Enter these settings:

   | Setting | Value |
   |---|---|
   | Repository | `HanstonH/MingChuan-ML-Assignment-2` |
   | Branch | `master` |
   | Main file path | `app.py` |
   | App URL | Any available name |

5. Open **Advanced settings** and select Python 3.14, the version used to test the app. If it is not listed, select the newest one.
6. Click **Deploy**. Streamlit installs the packages in `requirements.txt` and starts the app, which can take a few minutes.
7. Open the public link, which ends in `.streamlit.app`, and check all three tabs.

## Step 4: Update the app

Streamlit redeploys the app after each push to GitHub:

```bash
git add app.py
git commit -m "Update app"
git push
```

## Troubleshooting

| Problem | Solution |
|---|---|
| 404 on a `github.io` link | That is GitHub Pages. Use the `.streamlit.app` link instead. |
| `streamlit: command not found` | Activate the environment: `source ~/wine-env/bin/activate` |
| `externally-managed-environment` | Activate the environment before running `pip install` |
| `ModuleNotFoundError` on Streamlit Cloud | Check that `requirements.txt` is on GitHub and lists the package |
| `FileNotFoundError` for the CSV | Push `winequality-white.csv` to the same folder as `app.py` |
| Packages fail to install on Streamlit Cloud | Delete the app and deploy it again with a different Python version |
| The app is asleep | Free apps sleep when unused. Open the link and click the button to wake it. |
