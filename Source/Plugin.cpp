#include <juce_audio_utils/juce_audio_utils.h>

struct Stroke { int start, end, fx; float amount = 1.0f; };

class Processor : public juce::AudioProcessor, private juce::Timer
{
public:
    Processor() : juce::AudioProcessor (BusesProperties()
        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)) { startTimerHz (4); }
    ~Processor() override { stopTimer(); }

    juce::AudioBuffer<float> dry;       // voz capturada
    double fileRate = 0.0;
    juce::Array<Stroke> strokes;
    std::atomic<double> bpm { 120.0 };
    std::atomic<int> length { 0 }, playhead { 0 };
    std::atomic<bool> dirty { false }, hostPlaying { false };

    void allocate (double rate)
    {
        const juce::ScopedLock sl (dataLock);
        if (rate == fileRate) return;
        const juce::SpinLock::ScopedLockType al (lock);
        fileRate = rate;
        dry.setSize (2, (int) (rate * 300));   // hasta 5 minutos
        dry.clear();
        delta.setSize (2, 0);
        length = 0;
        strokes.clear();
    }

    void clearAll()
    {
        const juce::ScopedLock sl (dataLock);
        length = 0;
        dry.clear();
        strokes.clear();
        render();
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

        if (fx == 7) // robot
            return 1.6f * at (a + n) * (float) std::sin (juce::MathConstants<double>::twoPi * 60.0 * n / fileRate);

        if (fx == 8) // ardilla
        {
            const double grain = fileRate * 0.05;
            float sum = 0.0f;
            for (int t = 0; t < 2; ++t)
            {
                const double ph = std::fmod (n / grain + 0.5 * t, 1.0);
                const double w = std::sin (juce::MathConstants<double>::pi * ph);
                sum += at (a + n - (1.0 - ph) * grain * 0.4) * (float) (w * w);
            }
            return sum;
        }

        if (fx == 12) // lo-fi
        {
            const int hold = juce::jmax (1, (int) (fileRate / 7000.0));
            return std::round (at (a + n - n % hold) * 24.0f) / 24.0f;
        }

        return at (a + n);
    }

    // delta = lo que hay que sumar a la voz para que suenen los efectos
    void render()
    {
        const juce::ScopedLock sl (dataLock);
        dirty = false;
        const int len0 = length;
        const int total = len0 == 0 ? 0 : len0 + (int) (fileRate * 4.0);
        const int delay = juce::jmax (1, (int) (60.0 / bpm * fileRate / 2.0));
        const int fade  = juce::jmax (1, (int) (fileRate * 0.01));
        auto ramp = [fade] (int n, int len) { return juce::jmin (1.0f, juce::jmin (n, len - n) / (float) fade); };

        juce::AudioBuffer<float> out (2, total);
        out.clear();

        for (int ch = 0; ch < 2 && total > 0; ++ch)
        {
            std::vector<float> send ((size_t) total, 0.0f), wet ((size_t) total, 0.0f), room ((size_t) total, 0.0f);

            for (auto st : strokes)
            {
                const int len = st.end - st.start;
                if (st.end > len0) continue;

                juce::IIRFilter high, low;
                high.setCoefficients (juce::IIRCoefficients::makeHighPass (fileRate, 500.0));
                low.setCoefficients (juce::IIRCoefficients::makeLowPass (fileRate, 2800.0));

                for (int n = 0; n < len; ++n)
                {
                    const int i = st.start + n;
                    const float voice = dry.getSample (ch, i);

                    if (st.fx == 0)  { send[(size_t) i] = voice * ramp (n, len) * st.amount; continue; }
                    if (st.fx == 10) { room[(size_t) i] = voice * ramp (n, len) * st.amount; continue; }
                    if (st.fx == 11) // eco invertido, antes de la palabra
                    {
                        float level = 0.6f * st.amount;
                        for (int r = 1; r <= 3; ++r, level *= 0.6f)
                        {
                            const int j = st.start - r * delay + n;
                            if (j >= 0 && j < st.start)
                                out.addSample (ch, j, dry.getSample (ch, st.end - 1 - n) * ramp (n, len) * level);
                        }
                        continue;
                    }

                    float x = effect (st.fx, ch, st.start, n, len);
                    if (st.fx == 6)
                        x = juce::jlimit (-0.7f, 0.7f, 2.0f * low.processSingleSampleRaw (high.processSingleSampleRaw (x)));

                    if (st.fx == 9)
                        x = 0.5f * std::tanh (6.0f * low.processSingleSampleRaw (high.processSingleSampleRaw (x)));

                    const float g = ramp (n, len) * st.amount;
                    out.setSample (ch, i, out.getSample (ch, i) * (1.0f - g) + (x - voice) * g);
                }
            }

            for (int i = delay; i < total; ++i)
            {
                wet[(size_t) i] = send[(size_t) (i - delay)] + 0.5f * wet[(size_t) (i - delay)];
                out.addSample (ch, i, 0.7f * wet[(size_t) i]);
            }

            juce::Reverb reverb;
            reverb.setSampleRate (fileRate);
            reverb.setParameters ({ 0.8f, 0.4f, 0.4f, 0.0f, 1.0f, 0.0f });
            reverb.processMono (room.data(), total);
            out.addFrom (ch, 0, room.data(), total);
        }

        const juce::SpinLock::ScopedLockType al (lock);
        std::swap (delta, out);
    }

    void prepareToPlay (double rate, int) override { allocate (rate); }
    void releaseResources() override {}

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::int64 time = -1;
        bool isPlaying = false;

        if (auto* head = getPlayHead())
            if (auto pos = head->getPosition())
            {
                if (auto t = pos->getBpm()) if (*t > 20.0) bpm = *t;
                if (auto t = pos->getTimeInSamples()) time = *t;
                isPlaying = pos->getIsPlaying();
            }

        hostPlaying = isPlaying;
        const juce::SpinLock::ScopedTryLockType sl (lock);
        if (! sl.isLocked() || ! isPlaying || time < 0) return;

        const int channels = juce::jmin (2, buffer.getNumChannels());
        for (int i = 0; i < buffer.getNumSamples(); ++i)
        {
            const juce::int64 p = time + i;
            if (p >= dry.getNumSamples()) break;
            const int k = (int) p;

            for (int ch = 0; ch < channels; ++ch)
            {
                const float in = buffer.getSample (ch, i);
                if (std::abs (in - dry.getSample (ch, k)) > 0.0001f) dirty = true;
                dry.setSample (ch, k, in);
                if (k < delta.getNumSamples()) buffer.addSample (ch, i, delta.getSample (ch, k));
            }

            if (k + 1 > length && std::abs (buffer.getSample (0, i)) > 0.001f) length = k + 1;
            playhead = k;
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Wiidi EFX"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    // Guarda los efectos y la voz (comprimida en FLAC) dentro del proyecto
    void getStateInformation (juce::MemoryBlock& data) override
    {
        const juce::ScopedLock sl (dataLock);
        juce::MemoryOutputStream out (data, false);
        out.writeDouble (-2.0); // version del formato
        out.writeDouble (fileRate);
        out.writeDouble (bpm);
        out.writeInt (strokes.size());
        for (auto st : strokes) { out.writeInt (st.start); out.writeInt (st.end); out.writeInt (st.fx); out.writeFloat (st.amount); }
        if (length == 0) return;

        juce::MemoryBlock audio;
        {
            auto* stream = new juce::MemoryOutputStream (audio, false);
            juce::FlacAudioFormat flac;
            std::unique_ptr<juce::AudioFormatWriter> w (flac.createWriterFor (stream, fileRate, 2, 16, {}, 0));
            if (w == nullptr) { delete stream; return; }
            w->writeFromAudioSampleBuffer (dry, 0, length);
        }
        out.write (audio.getData(), audio.getSize());
    }

    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) size, false);
        double rate = in.readDouble();
        const bool v2 = rate == -2.0;
        if (v2) rate = in.readDouble();
        const double tempo = in.readDouble();
        if (rate < 8000.0 || rate > 400000.0) return;
        allocate (rate);

        const juce::ScopedLock sl (dataLock);
        if (tempo > 20.0) bpm = tempo;
        strokes.clear();
        for (int i = in.readInt(); i > 0 && ! in.isExhausted(); --i)
        {
            Stroke st;
            st.start = in.readInt(); st.end = in.readInt(); st.fx = in.readInt();
            if (v2) st.amount = juce::jlimit (0.0f, 1.0f, in.readFloat());
            if (st.start >= 0 && st.end > st.start && st.fx >= 0 && st.fx < 13) strokes.add (st);
        }

        juce::FlacAudioFormat flac;
        auto* rest = new juce::MemoryInputStream (juce::addBytesToPointer (data, (size_t) in.getPosition()),
                                                  (size_t) in.getNumBytesRemaining(), false);
        std::unique_ptr<juce::AudioFormatReader> r (flac.createReaderFor (rest, true));
        if (r != nullptr)
        {
            const int n = (int) juce::jmin (r->lengthInSamples, (juce::int64) dry.getNumSamples());
            r->read (&dry, 0, n, 0, true, true);
            length = n;
        }
        render();
    }

private:
    void timerCallback() override { if (dirty && ! hostPlaying) render(); }

    juce::CriticalSection dataLock;
    juce::SpinLock lock;
    juce::AudioBuffer<float> delta;
};

static const char* names[] = { "Eco", "Reversa", "Tartamudeo", "Demonio", "Cinta", "Doble", "Telefono",
                               "Robot", "Ardilla", "Radio", "Reverb", "Eco inverso", "Lo-fi" };
static juce::Colour colourFor (int i) { return juce::Colour::fromHSV (i / 13.0f, 0.65f, 1.0f, 1.0f); }

// Estilo de los botones: redondeados, con halo de color
struct Style : public juce::LookAndFeel_V4
{
    void drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour&, bool over, bool down) override
    {
        auto r = b.getLocalBounds().toFloat().reduced (3.0f);
        const bool on = b.getToggleState();
        const auto accent = b.findColour (b.getClickingTogglesState() ? juce::TextButton::buttonOnColourId
                                                                      : juce::TextButton::textColourOffId);
        if (on)
        {
            g.setColour (accent.withAlpha (0.25f));
            g.fillRoundedRectangle (r.expanded (3.0f), 13.0f);
        }
        const auto base = on ? accent : juce::Colour (0xff1b1830).brighter (over ? 0.25f : 0.0f);
        g.setGradientFill ({ base.brighter (down ? 0.0f : 0.15f), 0.0f, r.getY(),
                             base.darker (0.25f), 0.0f, r.getBottom(), false });
        g.fillRoundedRectangle (r, 10.0f);
        g.setColour (accent.withAlpha (on || over ? 0.9f : 0.35f));
        g.drawRoundedRectangle (r, 10.0f, 1.2f);
    }
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Processor& p) : juce::AudioProcessorEditor (p), proc (p)
    {
        setLookAndFeel (&style);
        for (auto* b : { &undo, &clear })
            b->setColour (juce::TextButton::textColourOffId, juce::Colour (0xffb9a8ff));
        for (int i = 0; i < 13; ++i)
        {
            auto& b = pads[i];
            b.setButtonText (names[i]);
            b.setClickingTogglesState (true);
            b.setRadioGroupId (1);
            b.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff1d1b2b));
            b.setColour (juce::TextButton::buttonOnColourId, colourFor (i));
            b.setColour (juce::TextButton::textColourOffId, colourFor (i));
            b.setColour (juce::TextButton::textColourOnId, juce::Colours::black);
            b.onClick = [this, i] { current = i; };
            addAndMakeVisible (b);
        }
        pads[0].setToggleState (true, juce::dontSendNotification);

        addAndMakeVisible (undo);
        addAndMakeVisible (clear);
        undo.onClick = [this] { proc.strokes.removeLast(); proc.render(); };
        clear.onClick = [this] { proc.clearAll(); zoom = 1.0; viewStart = 0.0; };
        setResizable (true, true);
        setResizeLimits (840, 460, 1600, 900);
        setSize (900, 480);
        startTimerHz (30);
    }

    ~Editor() override { setLookAndFeel (nullptr); }

    void paint (juce::Graphics& g) override
    {
        g.setGradientFill ({ juce::Colour (0xff17142a), 0, 0, juce::Colour (0xff08070d), 0, (float) getHeight(), false });
        g.fillAll();
        g.setFont (juce::FontOptions (28.0f, juce::Font::bold));
        g.setGradientFill ({ juce::Colour (0xffc084fc), 20.0f, 0.0f, juce::Colour (0xff22d3ee), 190.0f, 0.0f, false });
        g.drawText ("WIIDI EFX", 20, 10, 190, 32, juce::Justification::centredLeft);
        g.fillRect (20, 46, getWidth() - 40, 2);
        g.setColour (juce::Colours::grey);
        g.setFont (juce::FontOptions (13.0f));
        g.drawText ("by Wiidi", 190, 16, 90, 22, juce::Justification::centredLeft);
        g.setColour (juce::Colour (0xff100e1b));
        g.fillRoundedRectangle (wave.toFloat(), 14.0f);
        g.setColour (juce::Colour (0x558b5cf6));
        g.drawRoundedRectangle (wave.toFloat(), 14.0f, 1.5f);
        g.setFont (juce::FontOptions (14.0f));

        const int n = proc.length;
        if (n == 0)
        {
            g.setColour (juce::Colours::grey);
            g.drawText ("Dale a PLAY en FL y aqui aparecera tu voz", wave, juce::Justification::centred);
            return;
        }

        const float cy = (float) wave.getCentreY();
        for (int x = 0; x < wave.getWidth(); x += 3)
        {
            const int a = juce::jlimit (0, n - 1, sampleAt (wave.getX() + x));
            const int b = juce::jlimit (a + 1, n, sampleAt (wave.getX() + x + 3));
            const float h = 1.0f + juce::jmin (1.0f, proc.dry.getMagnitude (0, a, b - a))
                                    * wave.getHeight() * 0.42f;
            juce::Colour c (0xff8f89b5);
            float height = h;
            for (auto s : proc.strokes)
                if (a < s.end && b > s.start)
                {
                    c = colourFor (s.fx);
                    if (proc.hostPlaying && proc.playhead >= s.start && proc.playhead < s.end)
                    {
                        height = juce::jmin (h * (1.15f + 0.25f * std::sin (phase * 2.0f + x * 0.15f)), wave.getHeight() * 0.48f);
                        c = c.brighter (0.6f);
                    }
                }
            g.setColour (c.withAlpha (0.18f));
            g.fillRoundedRectangle (wave.getX() + (float) x - 1.5f, cy - height - 2.0f, 5.0f, height * 2.0f + 4.0f, 2.5f);
            g.setColour (c);
            g.fillRoundedRectangle (wave.getX() + (float) x, cy - height, 2.0f, height * 2.0f, 1.0f);
        }

        for (auto s : proc.strokes)
        {
            const int left = juce::jmax (wave.getX(), xOf (s.start)), right = juce::jmin (wave.getRight(), xOf (s.end));
            if (right <= left) continue;
            const float pulse = proc.playhead >= s.start && proc.playhead < s.end ? 0.35f : 0.12f;
            g.setColour (colourFor (s.fx).withAlpha (pulse));
            g.fillRoundedRectangle ((float) left, (float) wave.getY(), (float) (right - left), (float) wave.getHeight(), 6.0f);
            g.setColour (colourFor (s.fx));
            g.drawText (juce::String (names[s.fx]) + " " + juce::String (juce::roundToInt (s.amount * 100)) + "%",
                        left + 3, wave.getY() + 6, 130, 16, juce::Justification::centredLeft);
        }

        g.setColour (juce::Colours::white);
        const float px = (float) xOf (proc.playhead);
        if (proc.hostPlaying)
            for (int t = 1; t <= 24; ++t)
            {
                if (px - t < wave.getX() || px - t > wave.getRight()) continue;
                g.setColour (juce::Colours::white.withAlpha (0.25f * (1.0f - t / 24.0f)));
                g.fillRect (px - (float) t, (float) wave.getY(), 1.0f, (float) wave.getHeight());
            }
        if (ripple > 0.0f)
        {
            const float r = 10.0f + (1.0f - ripple) * 60.0f;
            g.setColour (colourFor (current).withAlpha (ripple));
            g.drawEllipse (clickPoint.x - r, clickPoint.y - r, r * 2.0f, r * 2.0f, 3.0f);
        }
        g.setColour (juce::Colours::white);
        if (px >= wave.getX() && px <= wave.getRight())
            g.drawLine (px, (float) wave.getY(), px, (float) wave.getBottom(), 1.5f);
        g.setColour (juce::Colours::grey);
        g.drawText ("Clic: aplicar | Derecho: quitar | Rueda: intensidad | Ctrl+rueda: zoom | Shift+rueda: mover | Arrastra un borde: ajustar", 20, getHeight() - 28, getWidth() - 40, 20,
                    juce::Justification::centredLeft);
    }

    void resized() override
    {
        undo.setBounds (getWidth() - 220, 14, 100, 28);
        clear.setBounds (getWidth() - 112, 14, 92, 28);
        const int width = (getWidth() - 32) / 7;
        for (int i = 0; i < 13; ++i)
            pads[i].setBounds (16 + (i % 7) * width + 4, 56 + (i / 7) * 40, width - 8, 34);
        wave = { 20, 144, getWidth() - 40, getHeight() - 180 };
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        const int n = proc.length;
        if (n == 0 || ! wave.contains (e.getPosition())) return;
        const int at = sampleAt (e.x);
        dragged = -1;

        if (! e.mods.isRightButtonDown())
            for (int i = 0; i < proc.strokes.size(); ++i)
            {
                const auto st = proc.strokes[i];
                const bool onStart = std::abs (e.x - xOf (st.start)) < 7, onEnd = std::abs (e.x - xOf (st.end)) < 7;
                if (onStart || onEnd) { dragged = i; draggingStart = onStart; return; }
            }

        if (e.mods.isRightButtonDown())
        {
            for (int i = proc.strokes.size(); --i >= 0;)
                if (at >= proc.strokes[i].start && at < proc.strokes[i].end) proc.strokes.remove (i);
        }
        else
        {
            const int step = (int) (proc.fileRate * 0.02);
            const float limit = juce::jmax (0.005f, 0.08f * proc.dry.getMagnitude (0, 0, n));
            auto loud = [&] (int pos) { return pos >= 0 && pos + step < n && proc.dry.getMagnitude (0, pos, step) > limit; };
            if (! loud (at)) return;

            // busca hasta 80 ms de silencio a cada lado (maximo 1 segundo)
            auto edge = [&] (int dir)
            {
                int last = at, quiet = 0;
                for (int pos = at; quiet < 4 && std::abs (pos - at) < proc.fileRate && pos >= 0 && pos < n; pos += dir * step)
                {
                    if (loud (pos)) { last = pos; quiet = 0; } else ++quiet;
                }
                return last;
            };

            const Stroke s { edge (-1), juce::jmin (n, edge (1) + step), current };
            for (int i = proc.strokes.size(); --i >= 0;)
                if (s.start < proc.strokes[i].end && s.end > proc.strokes[i].start) proc.strokes.remove (i);
            proc.strokes.add (s);
            clickPoint = e.position;
            ripple = 1.0f;
        }
        proc.render();
        repaint();
    }

    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragged < 0 || dragged >= proc.strokes.size()) return;
        auto st = proc.strokes[dragged];
        const int at = juce::jlimit (0, (int) proc.length, sampleAt (e.x));
        const int shortest = (int) (proc.fileRate * 0.03);
        if (draggingStart) st.start = juce::jmax (0, juce::jmin (at, st.end - shortest));
        else               st.end = juce::jmax (at, st.start + shortest);
        proc.strokes.set (dragged, st);
        repaint();
    }

    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragged >= 0) proc.render();
        dragged = -1;
    }

    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override
    {
        const int n = proc.length;
        const double delta = wheel.deltaY != 0.0f ? wheel.deltaY : wheel.deltaX;
        if (n == 0 || delta == 0.0 || ! wave.contains (e.getPosition())) return;
        const int at = sampleAt (e.x);

        if (e.mods.isCtrlDown())
        {
            const double old = visible();
            zoom = juce::jlimit (1.0, 40.0, zoom * (delta > 0 ? 1.25 : 0.8));
            viewStart = at - (at - viewStart) * visible() / old;
        }
        else if (e.mods.isShiftDown())
            viewStart -= (delta > 0 ? 0.1 : -0.1) * visible();
        else
            for (int i = 0; i < proc.strokes.size(); ++i)
            {
                auto st = proc.strokes[i];
                if (at < st.start || at >= st.end) continue;
                st.amount = juce::jlimit (0.1f, 1.0f, st.amount + (delta > 0 ? 0.1f : -0.1f));
                proc.strokes.set (i, st);
                proc.render();
            }

        viewStart = juce::jlimit (0.0, juce::jmax (0.0, n - visible()), viewStart);
        repaint();
    }

private:
    void timerCallback() override
    {
        phase += 0.25f;
        ripple = juce::jmax (0.0f, ripple - 0.05f);
        repaint();
    }
    double visible() const { return juce::jmax (1.0, proc.length / zoom); }
    int sampleAt (int x) const { return (int) (viewStart + (x - wave.getX()) * visible() / wave.getWidth()); }
    int xOf (int sample) const { return wave.getX() + (int) ((sample - viewStart) * wave.getWidth() / visible()); }

    double zoom = 1.0, viewStart = 0.0;
    float phase = 0.0f, ripple = 0.0f;
    juce::Point<float> clickPoint;
    int dragged = -1;
    bool draggingStart = false;

    Processor& proc;
    Style style;
    juce::TextButton pads[13], undo { "Deshacer" }, clear { "Borrar voz" };
    juce::Rectangle<int> wave;
    int current = 0;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
