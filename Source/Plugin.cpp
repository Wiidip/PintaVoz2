#include <juce_audio_utils/juce_audio_utils.h>

struct Stroke { int start, end, fx; };
// 0 Eco, 1 Reversa, 2 Tartamudeo, 3 Demonio, 4 Cinta, 5 Doble, 6 Telefono

class Processor : public juce::AudioProcessor
{
public:
    Processor() : juce::AudioProcessor (BusesProperties()
        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)) {}

    // Datos usados por la ventana (solo desde el hilo de la interfaz)
    juce::AudioBuffer<float> dry, rendered;
    double fileRate = 44100.0;
    juce::Array<Stroke> strokes;
    juce::String sourcePath;
    std::atomic<double> bpm { 120.0 };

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
        sourcePath = file.getFullPathName();
        strokes.clear();
        render();
        return true;
    }

    // Sonido del efecto en la muestra n de una zona de "len" muestras que empieza en "a"
    float effect (int fx, int ch, int a, int n, int len) const
    {
        auto at = [this, ch] (double pos)
        {
            const int last = dry.getNumSamples() - 1;
            pos = juce::jlimit (0.0, (double) last, pos);
            const int i = (int) pos;
            const float f = (float) (pos - i);
            return dry.getSample (ch, i) * (1.0f - f) + dry.getSample (ch, juce::jmin (i + 1, last)) * f;
        };

        if (fx == 1) return at (a + len - 1 - n);

        if (fx == 2)
        {
            const int slice = juce::jmax (1, (int) (60.0 / bpm * fileRate / 4.0)); // semicorchea
            const int k = n % slice;
            const float g = juce::jmin (1.0f, juce::jmin (k, slice - k) / (float) (fileRate * 0.003));
            return at (a + k) * g;
        }

        if (fx == 3) // voz grave
        {
            const double grain = fileRate * 0.05;
            float sum = 0.0f;
            for (int t = 0; t < 2; ++t)
            {
                const double ph = std::fmod (n / grain + 0.5 * t, 1.0);
                const double w = std::sin (juce::MathConstants<double>::pi * ph);
                sum += at (a + n - ph * grain * 0.3) * (float) (w * w);
            }
            return sum;
        }

        if (fx == 4) // frenado de cinta
            return at (a + n - (double) n * n / (2.0 * len)) * std::pow (1.0f - n / (float) len, 0.3f);

        if (fx == 5) // doble voz
        {
            const double delay = fileRate * (0.022 + 0.004 * std::sin (n * 4.0 / fileRate));
            return 0.75f * (at (a + n) + 0.8f * at (a + n - delay));
        }

        return at (a + n);
    }

    void render()
    {
        const int length = dry.getNumSamples();
        if (length == 0) return;

        const int total = length + (int) (fileRate * 4.0);
        const int delay = juce::jmax (1, (int) (60.0 / bpm * fileRate / 2.0)); // corchea
        const int fade  = juce::jmax (1, (int) (fileRate * 0.01));
        auto ramp = [fade] (int n, int len) { return juce::jmin (1.0f, juce::jmin (n, len - n) / (float) fade); };

        juce::AudioBuffer<float> out (2, total);
        out.clear();

        for (int ch = 0; ch < 2; ++ch)
        {
            out.copyFrom (ch, 0, dry, ch, 0, length);
            std::vector<float> send ((size_t) total, 0.0f), wet ((size_t) total, 0.0f);

            for (auto st : strokes)
            {
                const int len = st.end - st.start;

                if (st.fx == 0)
                {
                    for (int n = 0; n < len; ++n)
                        send[(size_t) (st.start + n)] = dry.getSample (ch, st.start + n) * ramp (n, len);
                    continue;
                }

                juce::IIRFilter high, low;
                high.setCoefficients (juce::IIRCoefficients::makeHighPass (fileRate, 500.0));
                low.setCoefficients (juce::IIRCoefficients::makeLowPass (fileRate, 2800.0));

                for (int n = 0; n < len; ++n)
                {
                    float x = effect (st.fx, ch, st.start, n, len);
                    if (st.fx == 6)
                        x = juce::jlimit (-0.7f, 0.7f, 2.0f * low.processSingleSampleRaw (high.processSingleSampleRaw (x)));

                    const float g = ramp (n, len);
                    const float old = out.getSample (ch, st.start + n);
                    out.setSample (ch, st.start + n, old * (1.0f - g) + x * g);
                }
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
        if (auto* head = getPlayHead())
            if (auto pos = head->getPosition())
                if (auto tempo = pos->getBpm())
                    if (*tempo > 20.0) bpm = *tempo;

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
    void getStateInformation (juce::MemoryBlock& data) override
    {
        juce::MemoryOutputStream out (data, false);
        out.writeString (sourcePath);
        out.writeDouble (bpm);
        out.writeInt (strokes.size());
        for (auto st : strokes) { out.writeInt (st.start); out.writeInt (st.end); out.writeInt (st.fx); }
    }

    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) size, false);
        const juce::String path = in.readString();
        const double tempo = in.readDouble();
        if (! juce::File::isAbsolutePath (path) || ! load (juce::File (path))) return;
        if (tempo > 20.0) bpm = tempo;

        for (int i = in.readInt(); i > 0 && ! in.isExhausted(); --i)
        {
            Stroke st;
            st.start = in.readInt(); st.end = in.readInt(); st.fx = in.readInt();
            if (st.start >= 0 && st.end > st.start && st.end <= dry.getNumSamples())
                strokes.add (st);
        }
        render();
    }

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
        fx.addItemList ({ "Eco", "Reversa", "Tartamudeo", "Demonio", "Cinta", "Doble", "Telefono" }, 1);
        fx.setSelectedId (1);
        addAndMakeVisible (fx);

        open.onClick = [this] { chooseFile(); };
        play.onClick = [this] { proc.render(); proc.play(); };
        stop.onClick = [this] { proc.playing = false; };
        undo.onClick = [this] { proc.strokes.removeLast(); proc.render(); repaint(); };
        save.onClick = [this]
        {
            proc.render();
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
            for (auto s : proc.strokes)
            {
                g.setColour (colourFor (s.fx));
                paintRegion (g, s.start, s.end);
                g.setColour (juce::Colours::white);
                g.drawText (fx.getItemText (s.fx), wave.getX() + (int) ((juce::int64) s.start * wave.getWidth() / n),
                            wave.getY() + 4, 90, 16, juce::Justification::centredLeft);
            }
            if (dragging)
            {
                g.setColour (colourFor (fx.getSelectedItemIndex()));
                paintRegion (g, juce::jmin (from, to), juce::jmax (from, to));
            }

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
        fx.setBounds (top.removeFromLeft (122).reduced (4, 0));
        for (auto* b : { &open, &play, &stop, &undo, &save })
            b->setBounds (top.removeFromLeft (122).reduced (4, 0));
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
            proc.strokes.add ({ juce::jmin (from, to), juce::jmax (from, to), fx.getSelectedItemIndex() });
            proc.render();
        }
        repaint();
    }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int, int) override { loadFile (juce::File (files[0])); }

private:
    static juce::Colour colourFor (int i)
    {
        return juce::Colour::fromHSV (i / 7.0f, 0.75f, 0.95f, 0.4f);
    }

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
        message = proc.load (f) ? "Elige un efecto y arrastra sobre una palabra"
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
    juce::ComboBox fx;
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
