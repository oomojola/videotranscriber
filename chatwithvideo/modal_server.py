import modal


image = modal.Image.debian_slim(python_version="3.12") \
        .apt_install(["ffmpeg"]) \
        .poetry_install_from_file("pyproject.toml")


app = modal.App(name="video-transcriber",image=image)


@app.function()
@modal.web_endpoint(docs=True)
def hello():
    return "Testing"
