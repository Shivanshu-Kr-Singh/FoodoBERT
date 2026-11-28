# Deploy the demo on Streamlit Community Cloud

Free, deployed straight from GitHub. The demo in this folder runs the rule-based extractor, because the NER model needs torch and the free tier has limited memory (see [README.md](README.md)).

## Before you start

1. Commit and push `demo/` to the `main` branch of `Shivanshu-Kr-Singh/FoodoBERT` (git commands at the end). The repository must be public.
2. Check on GitHub that `demo/app.py`, `demo/requirements.txt` and `demo/data/sample_kg.nt` are there.

## Click by click

1. Open <https://share.streamlit.io\> and click **Continue to sign-in**, then **Continue with GitHub**. Enter your GitHub login and accept the prompts. On first sign-in, fill in the account form and click **I accept**.
2. Authorise access to GitHub. If the page shows a "Workspaces warning" in the upper-left corner, open it and click **Connect GitHub account**, then **Authorize streamlit** on the GitHub page. Your workspace must be the one named after your GitHub user (`Shivanshu-Kr-Singh`), shown in the upper-left corner.
3. In the upper-right corner click **Create app**. Choose **Deploy a public app from GitHub**. (Older versions of the page ask "Do you already have an app?": click **Yup, I have an app.**)
4. Fill in the form:
   - Repository: `Shivanshu-Kr-Singh/FoodoBERT`
   - Branch: `main`
   - Main file path: `demo/app.py`
   - App URL: `foodobert-demo` (the page shows `foodobert-demo.streamlit.app`; if the name is taken, pick another such as `foodobert-demo-shivanshu`)
5. Click **Advanced settings**. Set **Python version** to **3.12**. Leave **Secrets** empty: the demo needs no secrets and no environment variables. Click **Save**.
6. Click **Deploy**. The page shows the build log on the right.

## Which requirements file is used

Streamlit's docs, "App dependencies for your Community Cloud app"
(<https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies>):

> "Python requirements files should be placed either in the root of your repository or in the same directory as your app's entrypoint file."

> "Community Cloud will search the directory where your entrypoint file is, then it will search the root of your repository."

> "...with any dependency file in your entrypoint file's directory taking precedence over any dependency file in the root of your repository."

So with the entrypoint `demo/app.py`, the file `demo/requirements.txt` is found first and the heavy `requirements.txt` in the repo root (torch, spaCy, Jupyter) should not be installed. Two cautions:

- The search is per directory and covers several file types (`uv.lock`, `Pipfile`, `environment.yml`, `requirements.txt`, `pyproject.toml`). `demo/` has only `requirements.txt`, so nothing else can win there. Do not add a `pyproject.toml`, `Pipfile` or `uv.lock` to `demo/`.
- This was checked in the docs only, not with a real build. **After the first build, read the log** (see below): it should list streamlit, rdflib, pyvis, numpy and pandas and should not download torch. If it installs the root requirements instead, the fix is to move the demo into its own small public repo (copy the contents of `demo/` to the repo root, and use `app.py` as the main file path).

Python version, from "Deploy your app on Community Cloud" (<https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy>): "Streamlit Community Cloud defaults to version 3.12. You can select a version of your choice from the 'Python version' dropdown in the 'Advanced settings' modal." The version is set in that dialog, so `demo/.python-version` is only a note for people running the app locally.

The app starts from the repository root, but the demo finds its data relative to `app.py`, so the subfolder works. The docs on "Status and limitations" (<https://docs.streamlit.io/deploy/streamlit-community-cloud/status>) say Streamlit also reads `.streamlit/config.toml` in the entrypoint's subdirectory (`demo/.streamlit/config.toml`).

## Build time

The docs say "Most apps are deployed within a few minutes". For five small packages expect about 2 to 5 minutes for the first build. A normal page load afterwards is about a second (the sample graph loads in under a second on a laptop). An app with no visits for 12 hours goes to sleep, and the next visitor clicks "Yes, get this app back up!" and waits for a restart.

## Logs and reboot

- **Logs:** open the app at `https://foodobert-demo.streamlit.app`, signed in to Streamlit, and click **Manage app** in the lower-right corner. The log panel shows the install and the app output. The overflow menu (three dots) at the bottom of the logs has **Download log**. Logs are visible only to users with write access to the repository.
- **Reboot:** from the same logs panel click the three-dot menu, then **Reboot app**, then confirm. Or at <https://share.streamlit.io\> click the three dots next to the app, then **Reboot**, then confirm. During a reboot visitors see "Your app is in the oven". Reboot also clears memory if the app shows "This app has gone over its resource limits".
- **Updates:** after you push to `main` the app updates by itself. A change to `requirements.txt` triggers a full reinstall, which takes a few minutes. (Source: <https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app\>\)
- Resource limits listed in those docs (as of February 2024, may change): memory 690 MB minimum and 2.7 GB maximum. The demo peaked at about 240 MB in local tests, after Extract, Retrieve and an Explore (SPARQL) query.

## Put the link in the root README

When the app is live, replace the placeholder "Live demo" line in `README.md` (repository root) with exactly this line, using your real app name:

```
**Live demo:** https://<app-name>.streamlit.app
```

For example `**Live demo:** https://foodobert-demo.streamlit.app`. Then commit and push.

## Commit and push

From the repository root:

```bash
git add demo README.md
git commit -m "feat: add lightweight Streamlit demo"
git push origin main
```
