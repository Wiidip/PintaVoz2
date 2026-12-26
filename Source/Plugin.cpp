#include <juce_audio_utils/juce_audio_utils.h>

class Processor : public juce::AudioProcessor
{
public:
    Processor() : juce::AudioProcessor (BusesProperties()
        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)) {}

    // Datos usados por la ventana (solo desde el hilo de la interfaz)
    juce::AudioBuffer<float> dry, rendered;
    double fileRate = 44100.0;
    juce::Array<juce::Range<int>> strokes;

    std::atomic<bool> playing { false };

    bool load (const juce::File& file)
    {
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (file));
        if (reader == nullptr || reader->lengthInSamples <= 0
             || reader->lengthInSamples > (juce::int64) (reader->sampleRate * 600))
            return false;

        dry.setSize (2, (int) reader->lengthInSamples);
        reader->read (&dry, 0, dry.getNumSamples(), 0, true, true);
        fileRate = reader->sampleRate;
        strokes.clear();
        render();
        return true;
    }

    // Aplica un eco solo a las zonas pintadas
    void render()
    {
        const int length = dry.getNumSamples();
        if (length == 0) return;

        const int total = length + (int) (fileRate * 3.0);
        const int delay = (int) (fileRate * 0.25);
        const int fade  = (int) (fileRate * 0.01);

        juce::AudioBuffer<float> out (2, total);
        out.clear();

        for (int ch = 0; ch < 2; ++ch)
        {
            out.copyFrom (ch, 0, dry, ch, 0, length);

            std::vector<float> send ((size_t) total, 0.0f), wet ((size_t) total, 0.0f);

            for (auto s : strokes)
                for (int i = s.getStart(); i < s.getEnd(); ++i)
                {
                    const int edge = juce::jmin (i - s.getStart(), s.getEnd() - i);
                    const float gain = juce::jmin (1.0f, edge / (float) fade);
                    send[(size_t) i] = dry.getSample (ch, i) * gain;
                }

            for (int i = delay; i < total; ++i)
            {
                wet[(size_t) i] = send[(size_t) (i - delay)] + 0.5f * wet[(size_t) (i - delay)];
                out.addSample (ch, i, 0.7f * wet[(size_t) i]);
            }
        }

        const juce::SpinLock::ScopedLockType sl (lock);
        std::swap (rendered, out);
    }

    void play()
    {
        const juce::SpinLock::ScopedLockType sl (lock);
        position = 0.0;
        playing = true;
    }

    void prepareToPlay (double rate, int) override { hostRate = rate; }
    void releaseResources() override {}

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        const juce::SpinLock::ScopedTryLockType sl (lock);
        if (! sl.isLocked() || ! playing) return;

        const double step = fileRate / hostRate;

        for (int i = 0; i < buffer.getNumSamples(); ++i)
        {
            const int p = (int) position;
            if (p + 1 >= rendered.getNumSamples()) { playing = false; break; }
            const float frac = (float) (position - p);

            for (int ch = 0; ch < juce::jmin (2, buffer.getNumChannels()); ++ch)
                buffer.addSample (ch, i, rendered.getSample (ch, p) * (1.0f - frac)
                                       + rendered.getSample (ch, p + 1) * frac);
            position += step;
        }
    }

    juce::File exportWav()
    {
        if (rendered.getNumSamples() == 0) return {};

        auto folder = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("PintaVoz");
        folder.createDirectory();
        auto file = folder.getNonexistentChildFile ("voz_con_eco", ".wav");

        std::unique_ptr<juce::FileOutputStream> stream (file.createOutputStream());
        if (stream == nullptr) return {};

        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatWriter> writer (wav.createWriterFor (stream.get(), fileRate, 2, 24, {}, 0));
        if (writer == nullptr) return {};
        stream.release(); // ahora el writer es el dueno

        if (! writer->writeFromAudioSampleBuffer (rendered, 0, rendered.getNumSamples())) return {};
        return file;
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "PintaVoz"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}

private:
    juce::SpinLock lock;
    double position = 0.0, hostRate = 44100.0;
};

class Editor : public juce::AudioProcessorEditor,
               public juce::FileDragAndDropTarget
{
public:
    explicit Editor (Processor& p) : juce::AudioProcessorEditor (p), proc (p)
    {
        for (auto* b : { &open, &play, &stop, &undo, &save })
            addAndMakeVisible (b);

        open.onClick = [this] { chooseFile(); };
        play.onClick = [this] { proc.play(); };
        stop.onClick = [this] { proc.playing = false; };
        undo.onClick = [this] { proc.strokes.removeLast(); proc.render(); repaint(); };
        save.onClick = [this]
        {
            auto f = proc.exportWav();
            message = f == juce::File() ? juce::String ("No se pudo exportar")
                                        : "Guardado en Documentos/PintaVoz: " + f.getFileName();
            if (f != juce::File())
                f.revealToUser();
            repaint();
        };
        setSize (760, 340);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff15151c));
        g.setColour (juce::Colour (0xff22222e));
        g.fillRect (wave);

        const int n = proc.dry.getNumSamples();
        if (n > 0)
        {
            g.setColour (juce::Colour (0x66ff8a3d));
            for (auto s : proc.strokes) paintRegion (g, s.getStart(), s.getEnd());
            if (dragging) paintRegion (g, juce::jmin (from, to), juce::jmax (from, to));

            g.setColour (juce::Colours::white);
            for (int x = 0; x < wave.getWidth(); ++x)
            {
                const int a = (int) ((juce::int64) x * n / wave.getWidth());
                const int b = (int) ((juce::int64) (x + 1) * n / wave.getWidth());
                const float peak = proc.dry.getMagnitude (0, a, juce::jmax (1, b - a));
                const float h = juce::jmin (1.0f, peak) * wave.getHeight() * 0.48f;
                g.drawVerticalLine (wave.getX() + x, wave.getCentreY() - h, wave.getCentreY() + h + 1.0f);
            }
        }

        g.setColour (juce::Colours::lightgrey);
        g.drawText (message, 12, getHeight() - 30, getWidth() - 24, 20, juce::Justification::centredLeft);
    }

    void resized() override
    {
        auto top = getLocalBounds().reduced (12).removeFromTop (32);
        for (auto* b : { &open, &play, &stop, &undo, &save })
            b->setBounds (top.removeFromLeft (140).reduced (4, 0));
        wave = getLocalBounds().reduced (12).withTrimmedTop (44).withTrimmedBottom (28);
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (proc.dry.getNumSamples() == 0 || ! wave.contains (e.getPosition())) return;
        dragging = true;
        from = to = sampleAt (e.x);
    }

    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragging) { to = sampleAt (e.x); repaint(); }
    }

    void mouseUp (const juce::MouseEvent&) override
    {
        if (! dragging) return;
        dragging = false;
        if (std::abs (to - from) > (int) (proc.fileRate * 0.03))
        {
            proc.strokes.add ({ juce::jmin (from, to), juce::jmax (from, to) });
            proc.render();
        }
        repaint();
    }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int, int) override { loadFile (juce::File (files[0])); }

private:
    int sampleAt (int x) const
    {
        const double r = juce::jlimit (0.0, 1.0, (x - wave.getX()) / (double) wave.getWidth());
        return (int) (r * proc.dry.getNumSamples());
    }

    void paintRegion (juce::Graphics& g, int a, int b)
    {
        const double k = wave.getWidth() / (double) proc.dry.getNumSamples();
        g.fillRect ((float) (wave.getX() + a * k), (float) wave.getY(), (float) ((b - a) * k), (float) wave.getHeight());
    }

    void loadFile (const juce::File& f)
    {
        proc.playing = false;
        message = proc.load (f) ? "Arrastra sobre una palabra para ponerle eco"
                                : "No pude abrir ese audio (usa WAV de menos de 10 minutos)";
        repaint();
    }

    void chooseFile()
    {
        chooser = std::make_unique<juce::FileChooser> ("Elige una voz", juce::File(), "*.wav;*.aif;*.aiff;*.mp3;*.flac");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& c)
                              { if (c.getResult().existsAsFile()) loadFile (c.getResult()); });
    }

    Processor& proc;
    juce::TextButton open { "Abrir voz" }, play { "Escuchar" }, stop { "Parar" },
                     undo { "Deshacer" }, save { "Exportar WAV" };
    std::unique_ptr<juce::FileChooser> chooser;
    juce::Rectangle<int> wave;
    juce::String message { "Abre o arrastra un archivo de voz" };
    bool dragging = false;
    int from = 0, to = 0;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
