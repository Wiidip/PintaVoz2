#include <juce_audio_utils/juce_audio_utils.h>

struct Stroke { int start, end, fx; float amount = 1.0f, a = 0.5f, b = 0.5f, low = 0.5f, mid = 0.5f, high = 0.5f, comp = 0.0f, vol = 0.5f; };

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
    std::atomic<bool> dirty { false }, hostPlaying { false }, bypass { false };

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

    static int step (float v) { return juce::jlimit (0, 4, juce::roundToInt (v * 4.0f)); }

    // Sonido del efecto en la muestra n de la zona
    float effect (const Stroke& st, int ch, int n) const
    {
        const int a = st.start, len = st.end - st.start;
        auto at = [this, ch] (double pos)
        {
            const int last = dry.getNumSamples() - 1;
            pos = juce::jlimit (0.0, (double) last, pos);
            const int i = (int) pos;
            const float f = (float) (pos - i);
            return dry.getSample (ch, i) * (1.0f - f) + dry.getSample (ch, juce::jmin (i + 1, last)) * f;
        };
        // cambio de tono por granos: shift < 0 grave, > 0 agudo
        auto pitch = [&] (double shift, double grain)
        {
            float sum = 0.0f;
            for (int t = 0; t < 2; ++t)
            {
                const double ph = std::fmod (n / grain + 0.5 * t, 1.0);
                const double w = std::sin (juce::MathConstants<double>::pi * ph);
                sum += at (a + n - (shift < 0 ? ph : 1.0 - ph) * grain * std::abs (shift)) * (float) (w * w);
            }
            return sum;
        };

        switch (st.fx)
        {
            case 1: // reversa por trozos
            {
                const int chunk = juce::jmax (1, (int) (len * (1.0f - 0.9f * juce::jmax (0.0f, st.a - 0.5f) * 2.0f)));
                const int first = n / chunk * chunk, size = juce::jmin (chunk, len - first);
                return at (a + first + size - 1 - (n - first));
            }
            case 2:
            {
                const double beats[] = { 0.125, 1.0 / 6, 0.25, 1.0 / 3, 0.5 };
                const int slice = juce::jmax (1, (int) (60.0 / bpm * fileRate * beats[step (st.a)]));
                const int k = n % slice;
                const double soft = fileRate * (0.001 + 0.008 * st.b);
                return at (a + k) * juce::jmin (1.0f, (float) (juce::jmin (k, slice - k) / soft));
            }
            case 3: return pitch (-(0.1 + 0.4 * st.a), fileRate * (0.02 + 0.06 * st.b));
            case 4:
                return at (a + n - (double) n * n * st.a / len)
                         * std::pow (1.0f - n / (float) len, 0.6f * st.b);
            case 5:
            {
                const double d = fileRate * (0.005 + 0.034 * st.a + 0.008 * st.b * std::sin (n * 4.0 / fileRate));
                return 0.75f * (at (a + n) + 0.8f * at (a + n - d));
            }
            case 7:
                return 1.6f * at (a + n) * (float) std::sin (juce::MathConstants<double>::twoPi * (20.0 + 80.0 * st.a) * n / fileRate);
            case 8: return pitch (0.15 + 0.5 * st.a, fileRate * (0.02 + 0.06 * st.b));
            case 12:
            {
                const int hold = juce::jmax (1, (int) (fileRate / (2000.0 + 10000.0 * st.a)));
                const float levels = std::pow (2.0f, 2.0f + 5.0f * st.b);
                return std::round (at (a + n - n % hold) * levels) / levels;
            }
            case 13: // coro
            {
                float sum = at (a + n);
                for (int v = 1; v <= 3; ++v)
                    sum += at (a + n - fileRate * (0.012 * v + 0.006 * st.a * std::sin (n * (2.0 + v + 4.0 * st.b) / fileRate)));
                return 0.4f * sum;
            }
            case 14: // glitch: repite o invierte trocitos
            {
                const int size = juce::jmax (1, (int) (fileRate * (0.02 + 0.1 * st.a)));
                const int block = n / size, k = n % size;
                const unsigned r = (unsigned) (block + 7) * 2654435761u >> 8;
                if ((r % 100) / 100.0f > st.b) return at (a + n);
                const float g = juce::jmin (1.0f, juce::jmin (k, size - k) / (float) (fileRate * 0.002));
                return g * at (a + (r % 2 ? block * size + size - k : juce::jmax (0, block - 1) * size + k));
            }
            case 15: // bajo el agua (el filtro se aplica despues)
                return at (a + n - fileRate * 0.004 * (1.0 + std::sin (n * (8.0 + 30.0 * st.b) / fileRate)));
            case 16: // vinilo: scratch
            {
                const double w = juce::MathConstants<double>::twoPi * (1.0 + 5.0 * st.b);
                return at (a + n + fileRate * 0.12 * st.a * std::sin (w * n / fileRate));
            }
            case 17: // subida: acelera y sube de tono
                return at (a + n + (double) n * n * st.a / (2.0 * len));
            case 18: // congelar
            {
                const int from = (int) (len * 0.8f * st.a), size = juce::jmax (2, (int) (fileRate * (0.04 + 0.1 * st.b)));
                if (n < from) return at (a + n);
                float sum = 0.0f;
                for (int t = 0; t < 2; ++t)
                {
                    const double ph = std::fmod ((n - from) / (double) size + 0.5 * t, 1.0);
                    const double w = std::sin (juce::MathConstants<double>::pi * ph);
                    sum += at (a + from + ph * size) * (float) (w * w);
                }
                return sum;
            }
            default: return at (a + n);
        }
    }

    void render()
    {
        const juce::ScopedLock sl (dataLock);
        dirty = false;
        const int len0 = length;
        const int total = len0 == 0 ? 0 : len0 + (int) (fileRate * 4.0);
        const int fade = juce::jmax (1, (int) (fileRate * 0.01));
        auto ramp = [fade] (int n, int len) { return juce::jmin (1.0f, juce::jmin (n, len - n) / (float) fade); };

        juce::AudioBuffer<float> out (2, total);
        out.clear();

        for (int ch = 0; ch < 2 && total > 0; ++ch)
            for (auto st : strokes)
            {
                const int len = st.end - st.start;
                if (st.end > len0) continue;

                const double beats[] = { 0.25, 1.0 / 3, 0.5, 0.75, 1.0 };
                const int delay = juce::jmax (1, (int) (60.0 / bpm * fileRate * beats[step (st.a)]));
                const int tail = juce::jmin (total - st.start, len + (int) (fileRate * 4.0));

                if (st.fx == 0) // eco
                {
                    std::vector<float> wet ((size_t) tail, 0.0f);
                    for (int i = delay; i < tail; ++i)
                    {
                        const int n = i - delay;
                        const float in = n < len ? dry.getSample (ch, st.start + n) * ramp (n, len) : 0.0f;
                        wet[(size_t) i] = in + 0.9f * st.b * wet[(size_t) n];
                        out.addSample (ch, st.start + i, 0.7f * st.amount * wet[(size_t) i]);
                    }
                }
                else if (st.fx == 10) // reverb
                {
                    std::vector<float> room ((size_t) tail, 0.0f);
                    for (int n = 0; n < len; ++n)
                        room[(size_t) n] = dry.getSample (ch, st.start + n) * ramp (n, len) * st.amount;
                    juce::Reverb reverb;
                    reverb.setSampleRate (fileRate);
                    reverb.setParameters ({ 0.6f + 0.39f * st.a, 0.8f * (1.0f - st.b), 0.4f, 0.0f, 1.0f, 0.0f });
                    reverb.processMono (room.data(), tail);
                    out.addFrom (ch, st.start, room.data(), tail);
                }
                else if (st.fx == 11) // eco inverso
                {
                    float level = 0.6f * st.amount;
                    const int repeats = 1 + step (st.b);
                    for (int r = 1; r <= repeats; ++r, level *= 0.6f)
                        for (int n = 0; n < len; ++n)
                        {
                            const int k = st.start - r * delay + n;
                            if (k >= 0 && k < st.start)
                                out.addSample (ch, k, dry.getSample (ch, st.end - 1 - n) * ramp (n, len) * level);
                        }
                }
                else
                {
                    const double centre = st.fx == 9 ? 600.0 + 1800.0 * st.b : st.fx == 15 ? 150.0 + 500.0 * st.a : 500.0 + 1400.0 * st.a;
                    juce::IIRFilter high, low;
                    high.setCoefficients (juce::IIRCoefficients::makeHighPass (fileRate, centre * 0.4));
                    low.setCoefficients (juce::IIRCoefficients::makeLowPass (fileRate, centre * 2.4));

                    for (int n = 0; n < len; ++n)
                    {
                        const int i = st.start + n;
                        float x = effect (st, ch, n);
                        if (st.fx == 6 || st.fx == 9)
                        {
                            const float f = low.processSingleSampleRaw (high.processSingleSampleRaw (x));
                            x = st.fx == 6 ? juce::jlimit (-0.7f, 0.7f, (1.0f + 2.0f * st.b) * f)
                                           : 0.5f * std::tanh ((2.0f + 10.0f * st.a) * f);
                        }
                        if (st.fx == 15) x = 1.4f * low.processSingleSampleRaw (x);
                        const float g = ramp (n, len) * st.amount;
                        out.setSample (ch, i, out.getSample (ch, i) * (1.0f - g) + (x - dry.getSample (ch, i)) * g);
                    }
                }
            }

        for (int ch = 0; ch < 2 && total > 0; ++ch)
            for (auto st : strokes)
            {
                if (st.end > len0 || (st.low == 0.5f && st.mid == 0.5f && st.high == 0.5f && st.comp == 0.0f && st.vol == 0.5f))
                    continue;

                auto gain = [] (float v) { return juce::Decibels::decibelsToGain ((v - 0.5f) * 24.0f); }; // +-12 dB
                juce::IIRFilter lowEq, midEq, highEq;
                lowEq.setCoefficients  (juce::IIRCoefficients::makeLowShelf   (fileRate, 200.0, 0.707, gain (st.low)));
                midEq.setCoefficients  (juce::IIRCoefficients::makePeakFilter (fileRate, 1200.0, 0.8, gain (st.mid)));
                highEq.setCoefficients (juce::IIRCoefficients::makeHighShelf  (fileRate, 5000.0, 0.707, gain (st.high)));

                const float threshold = juce::Decibels::decibelsToGain (-30.0f * st.comp);
                const float makeup    = juce::Decibels::decibelsToGain (10.0f * st.comp);
                const float attack  = (float) std::exp (-1.0 / (0.005 * fileRate));
                const float release = (float) std::exp (-1.0 / (0.08 * fileRate));
                float envelope = 0.0f;
                const int len = st.end - st.start;

                for (int n = 0; n < len; ++n)
                {
                    const int i = st.start + n;
                    const float voice = dry.getSample (ch, i), now = voice + out.getSample (ch, i);
                    float x = highEq.processSingleSampleRaw (midEq.processSingleSampleRaw (lowEq.processSingleSampleRaw (now)));

                    const float level = std::abs (x);
                    const float k = level > envelope ? attack : release;
                    envelope = k * envelope + (1.0f - k) * level;
                    if (st.comp > 0.0f)
                        x *= makeup * (envelope > threshold ? std::pow (envelope / threshold, -0.75f) : 1.0f); // ratio 4:1

                    x *= gain (st.vol);
                    out.addSample (ch, i, (x - now) * ramp (n, len));
                }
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
                if (! bypass && k < delta.getNumSamples() && delta.getSample (ch, k) != 0.0f)
                {
                    float y = in + delta.getSample (ch, k);
                    if (std::abs (y) > 0.9f) // limitador suave
                        y = std::copysign (0.9f + 0.1f * std::tanh ((std::abs (y) - 0.9f) * 10.0f), y);
                    buffer.setSample (ch, i, y);
                }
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
        out.writeDouble (-4.0); // version del formato
        out.writeDouble (fileRate);
        out.writeDouble (bpm);
        out.writeInt (strokes.size());
        for (auto st : strokes) { out.writeInt (st.start); out.writeInt (st.end); out.writeInt (st.fx); out.writeFloat (st.amount); out.writeFloat (st.a); out.writeFloat (st.b);
            for (float v : { st.low, st.mid, st.high, st.comp, st.vol }) out.writeFloat (v); }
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
        const bool v4 = rate == -4.0, v3 = v4 || rate == -3.0, v2 = v3 || rate == -2.0;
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
            if (v3) { st.a = juce::jlimit (0.0f, 1.0f, in.readFloat()); st.b = juce::jlimit (0.0f, 1.0f, in.readFloat()); }
            if (v4)
                for (float* v : { &st.low, &st.mid, &st.high, &st.comp, &st.vol }) *v = juce::jlimit (0.0f, 1.0f, in.readFloat());
            if (st.start >= 0 && st.end > st.start && st.fx >= 0 && st.fx < 19) strokes.add (st);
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
                               "Robot", "Ardilla", "Radio", "Reverb", "Eco inverso", "Lo-fi",
                               "Coro", "Glitch", "Bajo agua", "Vinilo", "Subida", "Congelar" };
static juce::Colour colourFor (int i) { return juce::Colour::fromHSV (i / 19.0f, 0.65f, 1.0f, 1.0f); }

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

// nombres de los dos parametros de cada efecto
static const char* params[19][2] = {
    { "Ritmo", "Repeticiones" }, { "Troceado", "" }, { "Ritmo", "Suavidad" }, { "Gravedad", "Grano" },
    { "Frenado", "Caida" }, { "Separacion", "Vaiven" }, { "Tono", "Saturacion" }, { "Frecuencia", "" },
    { "Agudeza", "Grano" }, { "Distorsion", "Tono" }, { "Tamano", "Brillo" }, { "Ritmo", "Repeticiones" },
    { "Resolucion", "Bits" },
    { "Anchura", "Velocidad" }, { "Tamano", "Caos" }, { "Profundidad", "Ondas" }, { "Recorrido", "Velocidad" },
    { "Fuerza", "" }, { "Punto", "Textura" } };

struct KnobStyle : public Style
{
    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float pos,
                           float from, float to, juce::Slider& k) override
    {
        const auto c = juce::Rectangle<int> (x, y, w, h).toFloat().getCentre();
        const float r = juce::jmin (w, h) * 0.5f - 5.0f, angle = from + pos * (to - from);
        const auto accent = k.findColour (juce::Slider::rotarySliderFillColourId);

        juce::Path back, value;
        back.addCentredArc (c.x, c.y, r + 2.0f, r + 2.0f, 0.0f, from, to, true);
        value.addCentredArc (c.x, c.y, r + 2.0f, r + 2.0f, 0.0f, from, angle, true);
        const juce::PathStrokeType line (3.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);
        g.setColour (juce::Colour (0xff2a2742));
        g.strokePath (back, line);
        g.setColour (accent.withAlpha (0.25f));
        g.strokePath (value, juce::PathStrokeType (8.0f));
        g.setColour (accent);
        g.strokePath (value, line);

        const float body = r - 5.0f;
        g.setColour (juce::Colours::black.withAlpha (0.45f));
        g.fillEllipse (c.x - body, c.y - body + 3.0f, body * 2.0f, body * 2.0f);
        g.setGradientFill ({ juce::Colour (0xff4a4763), c.x, c.y - body, juce::Colour (0xff17152a), c.x, c.y + body, false });
        g.fillEllipse (c.x - body, c.y - body, body * 2.0f, body * 2.0f);
        g.setColour (juce::Colours::white.withAlpha (0.12f));
        g.drawEllipse (c.x - body, c.y - body, body * 2.0f, body * 2.0f, 1.0f);
        g.setColour (juce::Colours::white);
        g.drawLine ({ c.getPointOnCircumference (body * 0.45f, angle), c.getPointOnCircumference (body * 0.85f, angle) }, 2.5f);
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
        for (int i = 0; i < 19; ++i)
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

        for (int i = 0; i < 8; ++i)
        {
            auto& k = knobs[i];
            k.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (juce::Slider::NoTextBox, true, 0, 0);
            k.setRange (i == 0 ? 0.1 : 0.0, 1.0);
            k.onValueChange = [this, i]
            {
                if (selected < 0 || selected >= proc.strokes.size()) return;
                auto st = proc.strokes[selected];
                const float v = (float) knobs[i].getValue();
                float* fields[] = { &st.amount, &st.a, &st.b, &st.low, &st.mid, &st.high, &st.comp, &st.vol };
                *fields[i] = v;
                proc.strokes.set (selected, st);
                if (! knobs[i].isMouseButtonDown()) proc.render();
            };
            k.onDragStart = [this] { snapshot(); };
            k.onDragEnd = [this] { proc.render(); };
            addChildComponent (k);
        }
        for (auto* b : { &before, &undo, &redo, &copy, &paste, &clear })
            addAndMakeVisible (b);
        before.setClickingTogglesState (true);
        paste.setClickingTogglesState (true);
        for (auto* b : { &before, &paste })
            b->setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xffc084fc));
        for (auto* b : { &before, &redo, &copy, &paste })
            b->setColour (juce::TextButton::textColourOffId, juce::Colour (0xffb9a8ff));
        before.onClick = [this] { proc.bypass = before.getToggleState(); };
        redo.onClick = [this] { travel (future, history); };
        copy.onClick = [this]
        {
            if (selected >= 0 && selected < proc.strokes.size()) { clipboard = proc.strokes[selected]; hasCopy = true; }
        };
        undo.onClick = [this] { travel (history, future); };
        clear.onClick = [this]
        {
            if (clear.getButtonText() != "Seguro?") { clear.setButtonText ("Seguro?"); return; }
            clear.setButtonText ("Borrar voz");
            history.clear(); future.clear();
            select (-1); proc.clearAll(); zoom = 1.0; viewStart = 0.0;
        };
        setResizable (true, true);
        setResizeLimits (840, 630, 1600, 900);
        setSize (900, 650);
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

        const int cell = (getWidth() - 40) / 8, top = getHeight() - 144;
        const juce::Rectangle<int> panels[] = { { 20, top, cell * 3 - 4, 112 },
                                                { 20 + cell * 3 + 4, top, cell * 3 - 8, 112 },
                                                { 20 + cell * 6 + 4, top, cell * 2 - 4, 112 } };
        const char* titles[] = { "EFECTO", "EQ", "COMPRESOR" };
        g.setFont (juce::FontOptions (11.0f, juce::Font::bold));
        for (int i = 0; i < 3; ++i)
        {
            g.setColour (juce::Colour (0xff141222));
            g.fillRoundedRectangle (panels[i].toFloat(), 12.0f);
            g.setColour (juce::Colour (0x338b5cf6));
            g.drawRoundedRectangle (panels[i].toFloat(), 12.0f, 1.0f);
            g.setColour (juce::Colour (0xff8f89b5));
            g.drawText (titles[i], panels[i].getX() + 12, top + 4, 90, 14, juce::Justification::centredLeft);
        }
        g.setFont (juce::FontOptions (12.0f));

        if (selected >= 0 && selected < proc.strokes.size())
        {
            const auto st = proc.strokes[selected];
            const juce::String labels[] = { "Intensidad", params[st.fx][0], params[st.fx][1],
                                            "Graves", "Medios", "Agudos", "Cantidad", "Volumen" };
            const float values[] = { st.amount, st.a, st.b, st.low, st.mid, st.high, st.comp, st.vol };
            g.setColour (colourFor (st.fx));
            for (int i = 0; i < 8; ++i)
                if (labels[i].isNotEmpty())
                {
                    const auto area = knobs[i].getBounds();
                    g.setColour (juce::Colours::white);
                    g.drawText (labels[i], area.getX() - 16, area.getY() - 14, area.getWidth() + 32, 14, juce::Justification::centred);
                    g.setColour (colourFor (st.fx));
                    g.drawText (juce::String (juce::roundToInt (values[i] * 100)) + "%",
                                area.getX(), area.getBottom() - 2, area.getWidth(), 14, juce::Justification::centred);
                }
        }
        else
        {
            g.setColour (juce::Colours::grey);
            g.drawText ("Haz clic en una palabra con efecto para ver sus controles", 20, getHeight() - 96, getWidth() - 40, 20,
                        juce::Justification::centred);
        }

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
        int x = getWidth() - 20 - 6 * 90;
        for (auto* b : { &before, &undo, &redo, &copy, &paste, &clear })
        {
            b->setBounds (x, 10, 90, 34);
            x += 90;
        }
        const int width = (getWidth() - 32) / 7;
        for (int i = 0; i < 19; ++i)
            pads[i].setBounds (16 + (i % 7) * width + 4, 56 + (i / 7) * 40, width - 8, 34);
        wave = { 20, 184, getWidth() - 40, getHeight() - 334 };
        const int cell = (getWidth() - 40) / 8;
        for (int i = 0; i < 8; ++i)
            knobs[i].setBounds (20 + i * cell + (cell - 64) / 2, getHeight() - 112, 64, 60);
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
                if (onStart || onEnd) { snapshot(); dragged = i; draggingStart = onStart; return; }
            }

        if (e.mods.isRightButtonDown())
        {
            for (int i = proc.strokes.size(); --i >= 0;)
                if (at >= proc.strokes[i].start && at < proc.strokes[i].end) { snapshot(); proc.strokes.remove (i); select (-1); }
        }
        else
        {
            for (int i = 0; i < proc.strokes.size(); ++i)
                if (at >= proc.strokes[i].start && at < proc.strokes[i].end && proc.strokes[i].fx == current && ! paste.getToggleState())
                {
                    select (i);
                    return;
                }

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

            Stroke s { edge (-1), juce::jmin (n, edge (1) + step), current };
            if (paste.getToggleState() && hasCopy)
            {
                const int from = s.start, to = s.end; s = clipboard; s.start = from; s.end = to;
            }
            snapshot();
            for (int i = proc.strokes.size(); --i >= 0;)
                if (s.start < proc.strokes[i].end && s.end > proc.strokes[i].start) proc.strokes.remove (i);
            proc.strokes.add (s);
            select (proc.strokes.size() - 1);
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
                snapshot();
                st.amount = juce::jlimit (0.1f, 1.0f, st.amount + (delta > 0 ? 0.1f : -0.1f));
                proc.strokes.set (i, st);
                select (i);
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
    void snapshot()
    {
        history.add (proc.strokes);
        if (history.size() > 50) history.remove (0);
        future.clear();
    }

    void travel (juce::Array<juce::Array<Stroke>>& from_, juce::Array<juce::Array<Stroke>>& to_)
    {
        if (from_.isEmpty()) return;
        to_.add (proc.strokes);
        proc.strokes = from_.removeAndReturn (from_.size() - 1);
        select (-1);
        proc.render();
    }

    juce::TextButton before { "Antes" }, redo { "Rehacer" }, copy { "Copiar" }, paste { "Pegar" };
    juce::Array<juce::Array<Stroke>> history, future;
    Stroke clipboard { 0, 0, 0 };
    bool hasCopy = false;

    void select (int index)
    {
        selected = index;
        const bool ok = index >= 0 && index < proc.strokes.size();
        const auto st = ok ? proc.strokes[index] : Stroke { 0, 0, 0 };
        const float values[] = { st.amount, st.a, st.b, st.low, st.mid, st.high, st.comp, st.vol };
        for (int i = 0; i < 8; ++i)
        {
            knobs[i].setValue (values[i], juce::dontSendNotification);
            knobs[i].setColour (juce::Slider::rotarySliderFillColourId, colourFor (st.fx));
            knobs[i].setVisible (ok && (i == 0 || i > 2 || juce::String (params[st.fx][i - 1]).isNotEmpty()));
        }
        repaint();
    }

    juce::Slider knobs[8];
    int selected = -1;
    double visible() const { return juce::jmax (1.0, proc.length / zoom); }
    int sampleAt (int x) const { return (int) (viewStart + (x - wave.getX()) * visible() / wave.getWidth()); }
    int xOf (int sample) const { return wave.getX() + (int) ((sample - viewStart) * wave.getWidth() / visible()); }

    double zoom = 1.0, viewStart = 0.0;
    float phase = 0.0f, ripple = 0.0f;
    juce::Point<float> clickPoint;
    int dragged = -1;
    bool draggingStart = false;

    Processor& proc;
    KnobStyle style;
    juce::TextButton pads[19], undo { "Deshacer" }, clear { "Borrar voz" };
    juce::Rectangle<int> wave;
    int current = 0;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
