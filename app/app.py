import gradio as gr

from app.pipeline import pipeline


def run_analysis(image):
    if image is None:
        return None, None, "Please upload an image."

    try:
        annotated, mask, summary = pipeline.analyze(image)
        return annotated, mask, summary
    except Exception as error:
        return None, None, f"Analysis failed: {error}"


demo = gr.Interface(
    fn=run_analysis,
    inputs=gr.Image(type="pil", label="Upload a steel-surface image"),
    outputs=[
        gr.Image(type="numpy", label="YOLO detection overlay"),
        gr.Image(type="numpy", label="U-Net crack mask"),
        gr.Textbox(label="Analysis report", lines=10),
    ],
    title="Low-Cost Crack Identification System",
    description=(
        "Upload a steel-surface photograph to inspect it with the team's "
        "crack detection model. Segmentation and severity appear once the "
        "team's U-Net model is connected."
    ),
    flagging_mode="never",
)


if __name__ == "__main__":
    demo.launch()
