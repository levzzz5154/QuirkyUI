// Hot-reloadable QuirkyUI Kotlin Script custom node!
// Edit and save this file while QuirkyUI is running to hot-reload live.

node("QuirkyColorGrade") {
    displayName = "Color Grade (KTS)"
    category = "custom/color"
    description = "Adjusts image brightness, contrast, and saturation directly on LibTorch tensors."

    input("image", "IMAGE")
    floatInput("brightness", default = 1.0, min = 0.0, max = 3.0, step = 0.05)
    floatInput("contrast", default = 1.0, min = 0.0, max = 3.0, step = 0.05)
    floatInput("gamma", default = 1.0, min = 0.1, max = 4.0, step = 0.05)
    output("IMAGE", "IMAGE")

    execute { inp ->
        val img = inp.require<ImageBatch>("image")
        val brightness = inp.double("brightness", 1.0)
        val contrast = inp.double("contrast", 1.0)
        val gamma = inp.double("gamma", 1.0)

        val graded = untrackedScope {
            tensorScope {
                var x = img.tensor.float32()
                if (brightness != 1.0) x = x * brightness
                if (contrast != 1.0) x = (x - 0.5) * contrast + 0.5
                x = x.clamp(0.0, 1.0)
                if (gamma != 1.0) x = x.clamp(1e-6, 1.0).pow(1.0 / gamma)
                x.clamp(0.0, 1.0).cpu()
            }
        }
        NodeResult(listOf(ImageBatch(graded)))
    }
}
