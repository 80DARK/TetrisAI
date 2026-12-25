#pragma once
#include <windows.h>
#include <gdiplus.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "crack_runner.hpp"
#include "ga.hpp"

// Colores del tema oscuro de laboratorio
namespace Theme {
    inline Gdiplus::Color rgb(uint32_t hex, BYTE a = 255) {
        return Gdiplus::Color(a,
            static_cast<BYTE>((hex >> 16) & 0xFF),
            static_cast<BYTE>((hex >> 8) & 0xFF),
            static_cast<BYTE>(hex & 0xFF));
    }

    inline const Gdiplus::Color Bg()           { return rgb(0x080B10); }
    inline const Gdiplus::Color Panel()        { return rgb(0x10151E); }
    inline const Gdiplus::Color PanelAlt()     { return rgb(0x0B0F17); }
    inline const Gdiplus::Color Border()       { return rgb(0x202A3B); }
    inline const Gdiplus::Color BorderStrong() { return rgb(0x314059); }
    inline const Gdiplus::Color Text()         { return rgb(0xE6EDF7); }
    inline const Gdiplus::Color Muted()        { return rgb(0x8B9BB4); }
    inline const Gdiplus::Color Dim()          { return rgb(0x475569); }
    inline const Gdiplus::Color Accent()       { return rgb(0x38BDF8); }
    inline const Gdiplus::Color Gold()         { return rgb(0xFACC15); }
    inline const Gdiplus::Color Green()        { return rgb(0x4ADE80); }
    inline const Gdiplus::Color Danger()       { return rgb(0xFB7185); }
    inline const Gdiplus::Color Violet()       { return rgb(0xC084FC); }
}

enum class AppMode {
    GmCnn,      // Value CNN v2 Gran Maestro (models/cerebro_gm.tne)
    ProCnn,     // Value CNN v1 Pro cazadora de Tetrises (models/cerebro_pro.tne)
    CrackCnn,   // Value CNN v1 Supervivencia (models/cerebro_crack.tne)
    PolicyCnn,  // Policy CNN directa frame a frame (models/mejor_cerebro.tne)
    Evolution,  // Población de 36 agentes evolucionando desde Gen 1
    Human       // Modo jugador
};

enum class ButtonId {
    None = 0,
    ModeGm,
    ModePro,
    ModeCrack,
    ModePolicy,
    ModeEvo,
    ModeHuman,
    PlayPause,
    Speed1,
    Speed4,
    Speed16,
    SpeedTurbo,
    NextGen,
    FollowBest,
    ToggleFitness,
    ToggleSeed,
    MutDown,
    MutUp,
    SaveBrain,
    LoadBrain,
    Reset,
    HumanRestart,
    HumanExit
};

struct UiButton {
    ButtonId id = ButtonId::None;
    Gdiplus::RectF rect{};
    std::wstring label;
};

struct BoardHitbox {
    int agentIndex = -1;
    Gdiplus::RectF rect{};
};

struct AppUiState {
    AppMode mode = AppMode::Evolution;
    bool paused = false;
    int speedMode = 4; // 1, 4, 16, 0=TURBO
    bool followBest = true;
    int inspectedIndex = 0;
    std::wstring statusText = L"Listo.";
    ButtonId hoverButton = ButtonId::None;
    int hoverAgent = -1;
    int gensPerSec = 0;
};

inline void addRoundedRect(Gdiplus::GraphicsPath& path, const Gdiplus::RectF& r, float radius) {
    float d = radius * 2.0f;
    if (d > r.Width) d = r.Width;
    if (d > r.Height) d = r.Height;
    path.Reset();
    path.AddArc(r.X, r.Y, d, d, 180.0f, 90.0f);
    path.AddArc(r.X + r.Width - d, r.Y, d, d, 270.0f, 90.0f);
    path.AddArc(r.X + r.Width - d, r.Y + r.Height - d, d, d, 0.0f, 90.0f);
    path.AddArc(r.X, r.Y + r.Height - d, d, d, 90.0f, 90.0f);
    path.CloseFigure();
}

inline void fillRoundRect(Gdiplus::Graphics& g, const Gdiplus::RectF& r, float radius, const Gdiplus::Color& fill,
                          const Gdiplus::Color* border = nullptr, float borderWidth = 1.0f) {
    Gdiplus::GraphicsPath path;
    addRoundedRect(path, r, radius);
    Gdiplus::SolidBrush brush(fill);
    g.FillPath(&brush, &path);
    if (border) {
        Gdiplus::Pen pen(*border, borderWidth);
        g.DrawPath(&pen, &path);
    }
}

class DashboardRenderer {
public:
    std::vector<UiButton> buttons;
    std::vector<BoardHitbox> boardHitboxes;

    HDC memDC = nullptr;
    HBITMAP memBmp = nullptr;
    HBITMAP oldBmp = nullptr;
    int bufW = 0;
    int bufH = 0;

    ~DashboardRenderer() { releaseBuffer(); }

    void releaseBuffer() {
        if (memDC) {
            if (oldBmp) SelectObject(memDC, oldBmp);
            if (memBmp) DeleteObject(memBmp);
            DeleteDC(memDC);
            memDC = nullptr; memBmp = nullptr; oldBmp = nullptr;
            bufW = bufH = 0;
        }
    }

    void ensureBuffer(HDC targetDC, int w, int h) {
        if (w <= 0 || h <= 0) return;
        if (memDC && bufW == w && bufH == h) return;
        releaseBuffer();
        memDC = CreateCompatibleDC(targetDC);
        memBmp = CreateCompatibleBitmap(targetDC, w, h);
        oldBmp = static_cast<HBITMAP>(SelectObject(memDC, memBmp));
        bufW = w; bufH = h;
    }

    ButtonId hitTestButton(int x, int y) const {
        for (const auto& b : buttons) {
            if (x >= b.rect.X && x <= b.rect.X + b.rect.Width &&
                y >= b.rect.Y && y <= b.rect.Y + b.rect.Height) return b.id;
        }
        return ButtonId::None;
    }

    int hitTestBoard(int x, int y) const {
        for (const auto& hb : boardHitboxes) {
            if (x >= hb.rect.X && x <= hb.rect.X + hb.rect.Width &&
                y >= hb.rect.Y && y <= hb.rect.Y + hb.rect.Height) return hb.agentIndex;
        }
        return -1;
    }

    void render(HDC targetDC, int width, int height, const EvolutionManager& evo,
                const GmLiveRunner& gm, const CrackLiveRunner& pro, const CrackLiveRunner& crack,
                const PolicyCnnLiveRunner& policy, const TetrisGame& humanGame, const AppUiState& ui) {
        if (width < 400 || height < 300) return;
        ensureBuffer(targetDC, width, height);

        Gdiplus::Graphics g(memDC);
        g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        g.SetTextRenderingHint(Gdiplus::TextRenderingHintClearTypeGridFit);

        buttons.clear();
        boardHitboxes.clear();

        Gdiplus::SolidBrush bgBrush(Theme::Bg());
        g.FillRectangle(&bgBrush, 0, 0, width, height);

        Gdiplus::FontFamily sans(L"Segoe UI");
        Gdiplus::FontFamily mono(L"Consolas");
        Gdiplus::Font fTitle(&sans, 13.5f, Gdiplus::FontStyleBold, Gdiplus::UnitPixel);
        Gdiplus::Font fSub(&sans, 10.5f, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel);
        Gdiplus::Font fH2(&sans, 12.5f, Gdiplus::FontStyleBold, Gdiplus::UnitPixel);
        Gdiplus::Font fBtn(&sans, 11.0f, Gdiplus::FontStyleBold, Gdiplus::UnitPixel);
        Gdiplus::Font fMono(&mono, 11.0f, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel);
        Gdiplus::Font fMonoBold(&mono, 12.5f, Gdiplus::FontStyleBold, Gdiplus::UnitPixel);
        Gdiplus::Font fSmall(&mono, 9.5f, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel);

        const float pad = 10.0f;
        const float topH = 54.0f;
        const float barH = 38.0f;
        const float botH = 166.0f;

        Gdiplus::RectF headerRect(pad, pad, width - pad * 2, topH);
        Gdiplus::RectF toolbarRect(pad, headerRect.GetBottom() + 7.0f, width - pad * 2, barH);
        float midY = toolbarRect.GetBottom() + 8.0f;
        float midH = height - midY - botH - pad - 8.0f;
        if (midH < 240.0f) midH = 240.0f;

        float leftW = (width - pad * 2 - 10.0f) * 0.56f;
        float rightW = (width - pad * 2 - 10.0f) - leftW;
        Gdiplus::RectF leftRect(pad, midY, leftW, midH);
        Gdiplus::RectF rightRect(leftRect.GetRight() + 10.0f, midY, rightW, midH);

        float botY = leftRect.GetBottom() + 8.0f;
        float chartW = (width - pad * 2 - 20.0f) * 0.55f;
        float distW = (width - pad * 2 - 20.0f) * 0.25f;
        float infoW = (width - pad * 2 - 20.0f) - chartW - distW;
        Gdiplus::RectF chartRect(pad, botY, chartW, botH);
        Gdiplus::RectF distRect(chartRect.GetRight() + 10.0f, botY, distW, botH);
        Gdiplus::RectF infoRect(distRect.GetRight() + 10.0f, botY, infoW, botH);

        const CrackLiveRunner& activeValRunner = (ui.mode == AppMode::ProCnn) ? pro : crack;
        if (ui.mode == AppMode::GmCnn) {
            drawHeaderGm(g, headerRect, gm, ui, fTitle, fSub, fSmall, fMonoBold);
        } else {
            drawHeader(g, headerRect, evo, activeValRunner, policy, ui, fTitle, fSub, fSmall, fMonoBold);
        }
        drawToolbar(g, toolbarRect, evo, ui, fBtn);

        if (ui.mode == AppMode::GmCnn) {
            drawCrackStageGeneric(g, leftRect, gm, L"IA Gran Maestro v2 (one-hot 1-4L + Next + vel. alta)", Theme::Gold(), fH2, fSub, fMonoBold, fSmall);
            drawValueBrainGeneric<GmConst::C2, GmConst::HW, GmConst::D_IN, GmConst::H1, GmConst::H2,
                                  TetrisValueNetV2::OFF_D1_W, TetrisValueNetV2::OFF_D2_W, TetrisValueNetV2::OFF_OUT_W>(
                g, rightRect, gm.loaded, gm.valueNet, L"Red Neuronal en vivo (TetrisValueNetV2 · 216k params)",
                L"GRAFO (INPUT 10×20 → CONV[8] → H1[128→18] → H2[64→12] → VALOR)",
                fH2, fSub, fSmall);
            drawRecentLinesChart(g, chartRect, L"Líneas por partida (IA Gran Maestro v2)",
                                 gm.recentLines, gm.game.linesCleared, fH2, fSub, fSmall);
            drawDistributionBars(g, distRect, gm.getActionDist(), L"Acciones reales ejecutadas",
                                 L"La IA mueve cada pieza frame a frame", fH2, fSub, fSmall, fMono);
        } else if (ui.mode == AppMode::ProCnn || ui.mode == AppMode::CrackCnn) {
            drawCrackStage(g, leftRect, activeValRunner, ui, fH2, fSub, fMonoBold, fSmall);
            drawCrackBrainInspector(g, rightRect, activeValRunner, fH2, fSub, fSmall, fMono, fMonoBold);
            const wchar_t* chartTitle = (ui.mode == AppMode::ProCnn)
                ? L"Líneas por partida (IA Pro · Cazadora de Tetrises)"
                : L"Líneas por partida (IA Supervivencia · Value CNN)";
            drawRecentLinesChart(g, chartRect, chartTitle,
                                 activeValRunner.recentLines, activeValRunner.game.linesCleared, fH2, fSub, fSmall);
            drawDistributionBars(g, distRect, activeValRunner.getActionDist(), L"Acciones reales ejecutadas",
                                 L"La IA mueve cada pieza frame a frame", fH2, fSub, fSmall, fMono);
        } else if (ui.mode == AppMode::PolicyCnn) {
            drawPolicyStage(g, leftRect, policy, ui, fH2, fSub, fMonoBold, fSmall);
            drawPolicyBrainInspector(g, rightRect, policy, fH2, fSub, fSmall, fMono, fMonoBold);
            drawRecentLinesChart(g, chartRect, L"Líneas por partida (Frame CNN directa)",
                                 policy.recentLines, policy.game.linesCleared, fH2, fSub, fSmall);
            drawDistributionBars(g, distRect, policy.getActionDist(), L"Acciones directas (Frame CNN)",
                                 L"Predicción de tecla directa desde píxeles", fH2, fSub, fSmall, fMono);
        } else if (ui.mode == AppMode::Human) {
            drawHumanPanel(g, leftRect, humanGame, fH2, fSub, fMonoBold, fBtn, ui);
            if (gm.loaded) {
                drawValueBrainGeneric<GmConst::C2, GmConst::HW, GmConst::D_IN, GmConst::H1, GmConst::H2,
                                      TetrisValueNetV2::OFF_D1_W, TetrisValueNetV2::OFF_D2_W, TetrisValueNetV2::OFF_OUT_W>(
                    g, rightRect, gm.loaded, gm.valueNet, L"Red Neuronal de referencia (IA GM v2)",
                    L"GRAFO (INPUT 10×20 → CONV[8] → H1[128→18] → H2[64→12] → VALOR)",
                    fH2, fSub, fSmall);
                drawRecentLinesChart(g, chartRect, L"Referencia IA GM v2 (últimas partidas)",
                                     gm.recentLines, gm.game.linesCleared, fH2, fSub, fSmall);
                drawDistributionBars(g, distRect, gm.getActionDist(), L"Acciones de IA GM v2",
                                     L"Referencia para comparar tu estilo", fH2, fSub, fSmall, fMono);
            } else {
                drawCrackBrainInspector(g, rightRect, pro.loaded ? pro : crack, fH2, fSub, fSmall, fMono, fMonoBold);
                drawRecentLinesChart(g, chartRect, L"Referencia IA Pro (últimas partidas)",
                                     pro.recentLines, pro.game.linesCleared, fH2, fSub, fSmall);
                drawDistributionBars(g, distRect, pro.getActionDist(), L"Acciones de IA Pro",
                                     L"Referencia para comparar tu estilo", fH2, fSub, fSmall, fMono);
            }
        } else {
            drawPopulationPanel(g, leftRect, evo, ui, fH2, fSub, fSmall);
            int inspectIdx = ui.inspectedIndex;
            if (inspectIdx < 0 || inspectIdx >= static_cast<int>(evo.agents.size())) inspectIdx = 0;
            drawInspectorPanel(g, rightRect, evo, inspectIdx, ui, fH2, fSub, fSmall, fMono, fMonoBold);
            drawEvolutionChart(g, chartRect, evo, fH2, fSub, fSmall);
            drawDistributionBars(g, distRect, evo.getActionDistribution(), L"Uso de acciones (Gen actual)",
                                 L"Detecta si la IA se queda en 1 tecla", fH2, fSub, fSmall, fMono);
        }

        drawHelpPanel(g, infoRect, evo, crack, policy, ui, fH2, fSmall, fSub);
        BitBlt(targetDC, 0, 0, width, height, memDC, 0, 0, SRCCOPY);
    }

private:
    void drawStringL(Gdiplus::Graphics& g, const std::wstring& s, const Gdiplus::Font& f,
                     float x, float y, const Gdiplus::Color& c) {
        Gdiplus::SolidBrush b(c);
        g.DrawString(s.c_str(), -1, &f, Gdiplus::PointF(x, y), &b);
    }

    void drawStringR(Gdiplus::Graphics& g, const std::wstring& s, const Gdiplus::Font& f,
                     const Gdiplus::RectF& r, const Gdiplus::Color& c,
                     Gdiplus::StringAlignment hAlign = Gdiplus::StringAlignmentCenter,
                     Gdiplus::StringAlignment vAlign = Gdiplus::StringAlignmentCenter) {
        Gdiplus::SolidBrush b(c);
        Gdiplus::StringFormat fmt;
        fmt.SetAlignment(hAlign);
        fmt.SetLineAlignment(vAlign);
        fmt.SetTrimming(Gdiplus::StringTrimmingEllipsisCharacter);
        g.DrawString(s.c_str(), -1, &f, r, &fmt, &b);
    }

    void drawHeaderGm(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const GmLiveRunner& gm,
                      const AppUiState&, const Gdiplus::Font& fTitle, const Gdiplus::Font& fSub,
                      const Gdiplus::Font& fLabel, const Gdiplus::Font& fVal) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);

        Gdiplus::RectF logoBox(r.X + 12.0f, r.Y + 11.0f, 32.0f, 32.0f);
        auto logoBorder = Theme::BorderStrong();
        fillRoundRect(g, logoBox, 7.0f, Theme::PanelAlt(), &logoBorder);
        Gdiplus::SolidBrush bCyan(Theme::Accent()), bGold(Theme::Gold()), bGreen(Theme::Green());
        g.FillRectangle(&bCyan, logoBox.X + 12.0f, logoBox.Y + 7.0f, 8.0f, 8.0f);
        g.FillRectangle(&bGold, logoBox.X + 3.0f, logoBox.Y + 17.0f, 8.0f, 8.0f);
        g.FillRectangle(&bCyan, logoBox.X + 12.0f, logoBox.Y + 17.0f, 8.0f, 8.0f);
        g.FillRectangle(&bGreen, logoBox.X + 21.0f, logoBox.Y + 17.0f, 8.0f, 8.0f);

        drawStringL(g, L"TETRIS AI LAB · C++17", fTitle, r.X + 54.0f, r.Y + 9.0f, Theme::Text());
        drawStringL(g, L"IA GRAN MAESTRO v2 · one-hot(1-4L) + Siguiente pieza + Velocidad alta · Reglas NES reales",
                    fSub, r.X + 54.0f, r.Y + 29.0f, Theme::Muted());

        struct Pill { std::wstring label; std::wstring val; Gdiplus::Color col; float w; };
        wchar_t buf[64];
        std::vector<Pill> pills;
        std::swprintf(buf, 64, L"%d", gm.game.level);
        pills.push_back({L"NIVEL", buf, Theme::Violet(), 68.0f});
        std::swprintf(buf, 64, L"%d", gm.game.linesCleared);
        pills.push_back({L"LÍNEAS", buf, Theme::Green(), 76.0f});
        std::swprintf(buf, 64, L"%d", gm.game.score);
        pills.push_back({L"PUNTAJE NES", buf, Theme::Gold(), 102.0f});
        std::swprintf(buf, 64, L"%d", gm.game.lineEvents[4]);
        pills.push_back({L"TETRIS (4L)", buf, Theme::Accent(), 86.0f});
        std::swprintf(buf, 64, L"%d%%", gm.game.getTetrisRatePercent());
        pills.push_back({L"TETRIS RATE", buf, Theme::Green(), 88.0f});
        std::swprintf(buf, 64, L"%d", gm.bestScore);
        pills.push_back({L"RÉCORD", buf, Theme::Gold(), 96.0f});

        float totalW = 0.0f;
        for (const auto& p : pills) totalW += p.w + 6.0f;
        float px = r.GetRight() - totalW - 6.0f;
        if (px > r.X + 430.0f) {
            for (const auto& p : pills) {
                Gdiplus::RectF pr(px, r.Y + 8.0f, p.w, 38.0f);
                fillRoundRect(g, pr, 7.0f, Theme::PanelAlt(), &border);
                drawStringR(g, p.label, fLabel, Gdiplus::RectF(pr.X + 4, pr.Y + 3, pr.Width - 8, 13),
                            Theme::Muted(), Gdiplus::StringAlignmentCenter, Gdiplus::StringAlignmentNear);
                drawStringR(g, p.val, fVal, Gdiplus::RectF(pr.X + 4, pr.Y + 17, pr.Width - 8, 18),
                            p.col, Gdiplus::StringAlignmentCenter, Gdiplus::StringAlignmentCenter);
                px += p.w + 6.0f;
            }
        }
    }

    void drawHeader(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const EvolutionManager& evo,
                    const CrackLiveRunner& crack, const PolicyCnnLiveRunner& policy,
                    const AppUiState& ui, const Gdiplus::Font& fTitle, const Gdiplus::Font& fSub,
                    const Gdiplus::Font& fLabel, const Gdiplus::Font& fVal) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);

        Gdiplus::RectF logoBox(r.X + 12.0f, r.Y + 11.0f, 32.0f, 32.0f);
        auto logoBorder = Theme::BorderStrong();
        fillRoundRect(g, logoBox, 7.0f, Theme::PanelAlt(), &logoBorder);
        Gdiplus::SolidBrush bCyan(Theme::Accent()), bGold(Theme::Gold()), bGreen(Theme::Green());
        g.FillRectangle(&bCyan, logoBox.X + 12.0f, logoBox.Y + 7.0f, 8.0f, 8.0f);
        g.FillRectangle(&bGold, logoBox.X + 3.0f, logoBox.Y + 17.0f, 8.0f, 8.0f);
        g.FillRectangle(&bCyan, logoBox.X + 12.0f, logoBox.Y + 17.0f, 8.0f, 8.0f);
        g.FillRectangle(&bGreen, logoBox.X + 21.0f, logoBox.Y + 17.0f, 8.0f, 8.0f);

        drawStringL(g, L"TETRIS AI LAB · C++17", fTitle, r.X + 54.0f, r.Y + 9.0f, Theme::Text());
        const wchar_t* sub = L"Redes neuronales sobre matriz cruda 10×20 · Puntuación clásica NES · Velocidad por nivel";
        if (ui.mode == AppMode::ProCnn)
            sub = L"IA PRO · Cazadora de Tetrises (4L) · 0 pts por moverse · Caída acelerada por nivel";
        else if (ui.mode == AppMode::CrackCnn)
            sub = L"SUPERVIVENCIA · Value CNN enfocada en aguantar partidas largas · Puntuación NES real";
        else if (ui.mode == AppMode::PolicyCnn)
            sub = L"FRAME CNN · Predicción directa de tecla ←/→/↻/↓ desde matriz cruda";
        drawStringL(g, sub, fSub, r.X + 54.0f, r.Y + 29.0f, Theme::Muted());

        struct Pill { std::wstring label; std::wstring val; Gdiplus::Color col; float w; };
        wchar_t buf[64];
        std::vector<Pill> pills;

        if (ui.mode == AppMode::ProCnn || ui.mode == AppMode::CrackCnn) {
            std::swprintf(buf, 64, L"%d", crack.game.level);
            pills.push_back({L"NIVEL", buf, Theme::Violet(), 68.0f});
            std::swprintf(buf, 64, L"%d", crack.game.linesCleared);
            pills.push_back({L"LÍNEAS", buf, Theme::Green(), 76.0f});
            std::swprintf(buf, 64, L"%d", crack.game.score);
            pills.push_back({L"PUNTAJE NES", buf, Theme::Gold(), 102.0f});
            std::swprintf(buf, 64, L"%d", crack.game.lineEvents[4]);
            pills.push_back({L"TETRIS (4L)", buf, Theme::Accent(), 86.0f});
            std::swprintf(buf, 64, L"%d%%", crack.game.getTetrisRatePercent());
            pills.push_back({L"TETRIS RATE", buf, Theme::Green(), 88.0f});
            std::swprintf(buf, 64, L"%d", crack.bestScore);
            pills.push_back({L"RÉCORD", buf, Theme::Gold(), 96.0f});
        } else if (ui.mode == AppMode::PolicyCnn) {
            std::swprintf(buf, 64, L"%d", policy.game.linesCleared);
            pills.push_back({L"LÍNEAS", buf, Theme::Green(), 82.0f});
            std::swprintf(buf, 64, L"%d", policy.game.piecesLocked);
            pills.push_back({L"PIEZAS", buf, Theme::Accent(), 82.0f});
            std::swprintf(buf, 64, L"%d", policy.game.score);
            pills.push_back({L"PUNTAJE", buf, Theme::Gold(), 92.0f});
            std::swprintf(buf, 64, L"%dL", policy.bestLines);
            pills.push_back({L"RÉCORD", buf, Theme::Green(), 82.0f});
            std::swprintf(buf, 64, L"%d", policy.gamesPlayed + 1);
            pills.push_back({L"PARTIDA", buf, Theme::Text(), 76.0f});
        } else {
            std::swprintf(buf, 64, L"%d", evo.generation);
            pills.push_back({L"GEN", buf, Theme::Accent(), 68.0f});
            std::swprintf(buf, 64, L"%d/%d", evo.aliveCount, evo.populationSize);
            pills.push_back({L"VIVOS", buf, Theme::Text(), 82.0f});
            std::swprintf(buf, 64, L"%.0f", evo.bestEverFitness);
            pills.push_back({L"RÉCORD FIT", buf, Theme::Gold(), 92.0f});
            std::swprintf(buf, 64, L"%d", evo.bestEverLines);
            pills.push_back({L"MÁX LÍNEAS", buf, Theme::Green(), 88.0f});
            std::swprintf(buf, 64, L"%d%%", static_cast<int>(evo.mutationRate * 100.0f + 0.5f));
            pills.push_back({L"MUTACIÓN", buf, Theme::Violet(), 78.0f});
        }

        float totalW = 0.0f;
        for (const auto& p : pills) totalW += p.w + 6.0f;
        float px = r.GetRight() - totalW - 6.0f;
        if (px > r.X + 430.0f) {
            for (const auto& p : pills) {
                Gdiplus::RectF pr(px, r.Y + 8.0f, p.w, 38.0f);
                fillRoundRect(g, pr, 7.0f, Theme::PanelAlt(), &border);
                drawStringR(g, p.label, fLabel, Gdiplus::RectF(pr.X + 4, pr.Y + 3, pr.Width - 8, 13),
                            Theme::Muted(), Gdiplus::StringAlignmentCenter, Gdiplus::StringAlignmentNear);
                drawStringR(g, p.val, fVal, Gdiplus::RectF(pr.X + 4, pr.Y + 17, pr.Width - 8, 18),
                            p.col, Gdiplus::StringAlignmentCenter, Gdiplus::StringAlignmentCenter);
                px += p.w + 6.0f;
            }
        }
    }

    void addButton(Gdiplus::Graphics& g, float& x, float y, float w, float h, ButtonId id,
                   const std::wstring& label, const Gdiplus::Font& f, const AppUiState& ui,
                   bool active = false, bool gold = false, bool danger = false, bool green = false) {
        Gdiplus::RectF r(x, y, w, h);
        bool hover = (ui.hoverButton == id);

        Gdiplus::Color fill = Theme::rgb(0x151D2B);
        Gdiplus::Color border = Theme::BorderStrong();
        Gdiplus::Color textCol = Theme::Text();

        if (active && green) {
            fill = Theme::rgb(0x22C55E);
            border = Theme::rgb(0x4ADE80);
            textCol = Theme::rgb(0x052E16);
        } else if (active && gold) {
            fill = Theme::rgb(0xFACC15);
            border = Theme::rgb(0xFDE047);
            textCol = Theme::rgb(0x1A1302);
        } else if (active) {
            fill = Theme::rgb(0x38BDF8);
            border = Theme::rgb(0x7DD3FC);
            textCol = Theme::rgb(0x06131F);
        } else if (danger) {
            fill = hover ? Theme::rgb(0x4C1D2A) : Theme::rgb(0x2D131C);
            border = hover ? Theme::Danger() : Theme::rgb(0x7F1D3A);
            textCol = Theme::rgb(0xFECDD3);
        } else if (hover) {
            fill = Theme::rgb(0x1E293B);
            border = Theme::Accent();
        }

        fillRoundRect(g, r, 6.0f, fill, &border);
        drawStringR(g, label, f, r, textCol);
        buttons.push_back({id, r, label});
        x += w + 6.0f;
    }

    void drawToolbar(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const EvolutionManager& evo,
                     const AppUiState& ui, const Gdiplus::Font& fBtn) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 9.0f, Theme::Panel(), &border);

        float x = r.X + 8.0f;
        float y = r.Y + 6.0f;
        float h = 26.0f;

        // Selector de modo
        addButton(g, x, y, 70, h, ButtonId::ModeGm, L"IA GM", fBtn, ui, ui.mode == AppMode::GmCnn, true);
        addButton(g, x, y, 68, h, ButtonId::ModePro, L"IA Pro", fBtn, ui, ui.mode == AppMode::ProCnn, false, false, true);
        addButton(g, x, y, 74, h, ButtonId::ModeCrack, L"Superviv.", fBtn, ui, ui.mode == AppMode::CrackCnn);
        addButton(g, x, y, 78, h, ButtonId::ModePolicy, L"Frame CNN", fBtn, ui, ui.mode == AppMode::PolicyCnn);
        addButton(g, x, y, 74, h, ButtonId::ModeEvo, L"Evolución", fBtn, ui, ui.mode == AppMode::Evolution);
        addButton(g, x, y, 68, h, ButtonId::ModeHuman, L"Jugar tú", fBtn, ui, ui.mode == AppMode::Human);

        x += 6.0f;
        addButton(g, x, y, 78, h, ButtonId::PlayPause, ui.paused ? L"Reanudar" : L"Pausar", fBtn, ui, ui.paused);
        addButton(g, x, y, 36, h, ButtonId::Speed1, L"1×", fBtn, ui, ui.speedMode == 1);
        addButton(g, x, y, 36, h, ButtonId::Speed4, L"4×", fBtn, ui, ui.speedMode == 4);
        addButton(g, x, y, 42, h, ButtonId::Speed16, L"16×", fBtn, ui, ui.speedMode == 16);
        addButton(g, x, y, 58, h, ButtonId::SpeedTurbo, L"TURBO", fBtn, ui, ui.speedMode == 0, true);

        if (ui.mode == AppMode::Evolution) {
            addButton(g, x, y, 60, h, ButtonId::NextGen, L"+1 Gen", fBtn, ui);
            addButton(g, x, y, 78, h, ButtonId::FollowBest, L"Auto-líder", fBtn, ui, ui.followBest);
            addButton(g, x, y, 118, h, ButtonId::ToggleFitness,
                      evo.shapedFitness ? L"Fit: Progreso" : L"Fit: Estricto", fBtn, ui, !evo.shapedFitness);
            addButton(g, x, y, 48, h, ButtonId::MutDown, L"Mut−", fBtn, ui);
            addButton(g, x, y, 48, h, ButtonId::MutUp, L"Mut+", fBtn, ui);
        }

        float rightX = r.GetRight() - 80.0f;
        if (rightX > x + 6.0f) {
            addButton(g, rightX, y, 72, h, ButtonId::Reset, L"Reiniciar", fBtn, ui, false, false, true);
        }
    }

    void drawTetrisBoard(Gdiplus::Graphics& g, const TetrisGame& game, float x, float y,
                         float cell, bool dead, bool showGhost,
                         int targetX = -99, int targetY = -99, int targetRot = -1) {
        using namespace TetrisConst;
        float w = COLS * cell;
        float h = ROWS * cell;

        Gdiplus::SolidBrush bg(Theme::rgb(0x05080D));
        g.FillRectangle(&bg, x, y, w, h);

        if (cell >= 6.0f) {
            Gdiplus::Pen gridPen(Gdiplus::Color(12, 255, 255, 255), 0.7f);
            for (int c = 1; c < COLS; ++c) g.DrawLine(&gridPen, x + c * cell, y, x + c * cell, y + h);
            for (int r = 1; r < ROWS; ++r) g.DrawLine(&gridPen, x, y + r * cell, x + w, y + r * cell);
        }

        float gap = (cell >= 9.0f) ? 1.0f : 0.45f;
        float inner = (cell - gap * 2.0f > 1.0f) ? (cell - gap * 2.0f) : 1.0f;

        Gdiplus::SolidBrush deadBlock(Theme::rgb(0x334155));
        Gdiplus::SolidBrush shine(Gdiplus::Color(50, 255, 255, 255));

        for (int r = 0; r < ROWS; ++r) {
            int rowOff = r * COLS;
            for (int c = 0; c < COLS; ++c) {
                int v = game.board[rowOff + c];
                if (v != 0) {
                    float bx = x + c * cell + gap;
                    float by = y + r * cell + gap;
                    if (dead) g.FillRectangle(&deadBlock, bx, by, inner, inner);
                    else {
                        Gdiplus::SolidBrush b(Theme::rgb(PIECE_COLORS[(v - 1) % 7]));
                        g.FillRectangle(&b, bx, by, inner, inner);
                        if (cell >= 11.0f) g.FillRectangle(&shine, bx, by, inner, inner * 0.24f);
                    }
                }
            }
        }

        if (game.alive) {
            // Objetivo elegido por la IA Crack (contorno celeste punteado)
            if (targetRot >= 0 && cell >= 10.0f) {
                Gdiplus::Pen tPen(Gdiplus::Color(170, 56, 189, 248), 1.4f);
                tPen.SetDashStyle(Gdiplus::DashStyleDash);
                Gdiplus::SolidBrush tFill(Gdiplus::Color(35, 56, 189, 248));
                for (int i = 0; i < 4; ++i) {
                    const auto& off = SHAPES[game.activeType][targetRot][i];
                    int gx = targetX + off.dx;
                    int ny = targetY + off.dy;
                    if (ny >= 0 && ny < ROWS && gx >= 0 && gx < COLS) {
                        g.FillRectangle(&tFill, x + gx * cell + gap, y + ny * cell + gap, inner, inner);
                        g.DrawRectangle(&tPen, x + gx * cell + gap, y + ny * cell + gap, inner, inner);
                    }
                }
            } else if (showGhost && cell >= 10.0f) {
                int gy = game.ghostY();
                Gdiplus::Pen ghostPen(Gdiplus::Color(65, 255, 255, 255), 1.0f);
                for (int i = 0; i < 4; ++i) {
                    const auto& off = SHAPES[game.activeType][game.activeRot][i];
                    int gx = game.activeX + off.dx;
                    int ny = gy + off.dy;
                    if (ny >= 0 && ny < ROWS && gx >= 0 && gx < COLS)
                        g.DrawRectangle(&ghostPen, x + gx * cell + gap, y + ny * cell + gap, inner, inner);
                }
            }

            Gdiplus::SolidBrush activeBrush(Theme::rgb(PIECE_COLORS[game.activeType % 7]));
            for (int i = 0; i < 4; ++i) {
                const auto& off = SHAPES[game.activeType][game.activeRot][i];
                int bx = game.activeX + off.dx;
                int by = game.activeY + off.dy;
                if (by >= 0 && by < ROWS && bx >= 0 && bx < COLS) {
                    float px = x + bx * cell + gap;
                    float py = y + by * cell + gap;
                    g.FillRectangle(&activeBrush, px, py, inner, inner);
                    if (cell >= 11.0f) g.FillRectangle(&shine, px, py, inner, inner * 0.26f);
                }
            }
        }

        if (dead) {
            Gdiplus::SolidBrush veil(Gdiplus::Color(115, 6, 9, 14));
            g.FillRectangle(&veil, x, y, w, h);
        }
    }

    template <typename RunnerT>
    void drawCrackStageGeneric(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const RunnerT& crack,
                               const wchar_t* stageTitle, const Gdiplus::Color& accentCol,
                               const Gdiplus::Font& fH2, const Gdiplus::Font& fSub,
                               const Gdiplus::Font& fVal, const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);

        drawStringL(g, stageTitle, fH2, r.X + 14.0f, r.Y + 9.0f, accentCol);
        drawStringL(g, L"Contorno punteado = destino elegido · Puntuación NES real (sin puntos por moverse)",
                    fSub, r.X + 14.0f, r.Y + 26.0f, Theme::Muted());

        if (!crack.loaded) {
            drawStringR(g, L"Modelo no encontrado en models/.", fH2, r, Theme::Danger());
            return;
        }

        float cell = std::floor((r.Height - 72.0f) / TetrisConst::ROWS);
        if (cell > 25.0f) cell = 25.0f;
        if (cell < 12.0f) cell = 12.0f;
        float bw = cell * TetrisConst::COLS;
        float bh = cell * TetrisConst::ROWS;
        float bx = r.X + 28.0f;
        float by = r.Y + 52.0f + (r.Height - 62.0f - bh) * 0.5f;

        Gdiplus::RectF frame(bx - 5, by - 5, bw + 10, bh + 10);
        fillRoundRect(g, frame, 8.0f, Theme::PanelAlt(), &accentCol, 1.5f);
        drawTetrisBoard(g, crack.game, bx, by, cell, !crack.game.alive, false,
                        crack.currentPlan.targetX, crack.currentPlan.targetY,
                        crack.currentPlan.actions.empty() ? -1 : crack.currentPlan.targetRot);

        float ix = bx + bw + 24.0f;
        float iw = r.GetRight() - ix - 16.0f;
        if (iw < 140.0f) return;

        auto drawStat = [&](float sx, float sy, float sw, const wchar_t* lbl, const std::wstring& val, const Gdiplus::Color& col) {
            Gdiplus::RectF sr(sx, sy, sw, 46.0f);
            fillRoundRect(g, sr, 7.0f, Theme::PanelAlt(), &border);
            drawStringL(g, lbl, fSmall, sx + 10, sy + 6, Theme::Muted());
            drawStringL(g, val, fVal, sx + 10, sy + 22, col);
        };

        wchar_t buf[96];
        float y = by;
        float hw = (iw - 8.0f) * 0.5f;
        std::swprintf(buf, 96, L"%d", crack.game.score);
        drawStat(ix, y, iw, L"PUNTAJE NES (40/100/300/1200 × NIVEL+1)", buf, Theme::Gold());
        y += 54.0f;
        std::swprintf(buf, 96, L"%d  (grav %d)", crack.game.level, crack.game.gravityInterval);
        drawStat(ix, y, hw, L"NIVEL / CAÍDA", buf, Theme::Violet());
        std::swprintf(buf, 96, L"%d%%", crack.game.getTetrisRatePercent());
        drawStat(ix + hw + 8.0f, y, hw, L"TETRIS RATE", buf, Theme::Green());
        y += 54.0f;
        std::swprintf(buf, 96, L"%d", crack.game.linesCleared);
        drawStat(ix, y, hw, L"LÍNEAS", buf, Theme::Green());
        std::swprintf(buf, 96, L"%d", crack.game.piecesLocked);
        drawStat(ix + hw + 8.0f, y, hw, L"PIEZAS", buf, Theme::Accent());

        y += 54.0f;
        Gdiplus::RectF brkBox(ix, y, iw, 64.0f);
        fillRoundRect(g, brkBox, 7.0f, Theme::PanelAlt(), &border);
        drawStringL(g, L"DESGLOSE DE LÍNEAS BORRADAS", fSmall, ix + 10, y + 6, Theme::Muted());
        std::swprintf(buf, 96, L"1L: %d    2L: %d    3L: %d",
                      crack.game.lineEvents[1], crack.game.lineEvents[2], crack.game.lineEvents[3]);
        drawStringL(g, buf, fSmall, ix + 10, y + 25, Theme::Text());
        std::swprintf(buf, 96, L"4L TETRIS: %d    B2B Racha: %d",
                      crack.game.lineEvents[4], crack.game.tetrisChain);
        drawStringL(g, buf, fVal, ix + 10, y + 41, Theme::Gold());

        y += 72.0f;
        Gdiplus::RectF npBox(ix, y, iw, 68.0f);
        fillRoundRect(g, npBox, 7.0f, Theme::PanelAlt(), &border);
        drawStringL(g, L"SIGUIENTE PIEZA", fSmall, ix + 10, y + 6, Theme::Muted());
        int nt = crack.game.nextType;
        Gdiplus::SolidBrush nb(Theme::rgb(TetrisConst::PIECE_COLORS[nt % 7]));
        for (int i = 0; i < 4; ++i) {
            const auto& off = TetrisConst::SHAPES[nt][0][i];
            g.FillRectangle(&nb, ix + 14.0f + off.dx * 11.0f, y + 22.0f + off.dy * 10.0f, 9.5f, 8.8f);
        }
        drawStringL(g, L"ACCIÓN ACTUAL", fSmall, ix + iw * 0.52f, y + 6, Theme::Muted());
        std::swprintf(buf, 96, L"%s  %s", TetrisConst::ACTION_SYMBOLS[crack.game.lastAction],
                      TetrisConst::ACTION_NAMES[crack.game.lastAction]);
        drawStringL(g, buf, fVal, ix + iw * 0.52f, y + 28, Theme::Gold());

        y += 76.0f;
        if (y + 52.0f < r.GetBottom()) {
            Gdiplus::RectF qBox(ix, y, iw, 56.0f);
            fillRoundRect(g, qBox, 7.0f, Theme::PanelAlt(), &border);
            drawStringL(g, L"COLA DE TECLAS FRAME A FRAME", fSmall, ix + 10, y + 6, Theme::Muted());
            std::wstring seqStr;
            size_t start = (crack.planStep > 0) ? crack.planStep - 1 : 0;
            for (size_t i = start; i < crack.currentPlan.actions.size() && i < start + 14; ++i) {
                seqStr += TetrisConst::ACTION_SYMBOLS[crack.currentPlan.actions[i]];
                seqStr += L" ";
            }
            if (seqStr.empty()) seqStr = L"·";
            drawStringL(g, seqStr, fVal, ix + 10, y + 26, Theme::Accent());
        }

        y += 64.0f;
        if (y + 38.0f < r.GetBottom()) {
            Gdiplus::RectF infoB(ix, y, iw, r.GetBottom() - y - 12.0f);
            fillRoundRect(g, infoB, 7.0f, Theme::rgb(0x0B1512), &border);
            std::swprintf(buf, 96, L"Récord: %d pts | %dL | %d%% Tetris | Partida #%d",
                          crack.bestScore, crack.bestLines, crack.bestTetrisRate, crack.gamesPlayed + 1);
            drawStringR(g, buf, fSmall, infoB, Theme::Green());
        }
    }

    template <int C2, int HW, int D_IN, int H1, int H2, size_t OFF_D1_W, size_t OFF_D2_W, size_t OFF_OUT_W, typename NetT>
    void drawValueBrainGeneric(Gdiplus::Graphics& g, const Gdiplus::RectF& r, bool loaded, const NetT& net,
                               const wchar_t* title, const wchar_t* graphLabel,
                               const Gdiplus::Font& fH2, const Gdiplus::Font& fSub, const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);

        drawStringL(g, title, fH2, r.X + 12.0f, r.Y + 9.0f, Theme::Text());
        drawStringL(g, L"Mapas convolucionales 3×3 y grafo denso ponderado (+peso celeste / −peso coral)",
                    fSub, r.X + 12.0f, r.Y + 26.0f, Theme::Muted());
        if (!loaded) return;
        const auto& c = net.lastCache;

        float mapAreaX = r.X + 12.0f, mapAreaY = r.Y + 48.0f, mapAreaW = r.Width - 24.0f;
        drawStringL(g, L"MAPAS CONV2 (8 × 10×20)", fSmall, mapAreaX, mapAreaY, Theme::Accent());
        mapAreaY += 15.0f;

        const float gap = 6.0f;
        float maxCardW = (mapAreaW - gap * 7.0f) / 8.0f;
        float mcW = (maxCardW - 4.0f) / TetrisConst::COLS;
        float mcH = 104.0f / TetrisConst::ROWS;
        float mc = std::max(2.5f, (mcW < mcH) ? mcW : mcH);
        float cardW = mc * TetrisConst::COLS + 4.0f;
        float cardH = mc * TetrisConst::ROWS + 4.0f;
        float ox = mapAreaX + (mapAreaW - (8.0f * cardW + 7.0f * gap)) * 0.5f;

        float convSummary[C2]{};
        for (int ch = 0; ch < C2; ++ch) {
            float cx = ox + ch * (cardW + gap);
            fillRoundRect(g, Gdiplus::RectF(cx, mapAreaY, cardW, cardH), 3.0f, Theme::rgb(0x06090F), &border);
            const float* feat = c.denseIn.data() + ch * HW;
            float maxAbs = 0.01f, sumAct = 0.0f;
            for (int i = 0; i < HW; ++i) { maxAbs = std::max(maxAbs, std::fabs(feat[i])); sumAct += feat[i]; }
            convSummary[ch] = std::tanh(sumAct / 60.0f);
            for (int py = 0; py < TetrisConst::ROWS; ++py)
                for (int px = 0; px < TetrisConst::COLS; ++px) {
                    float v = feat[py * TetrisConst::COLS + px] / maxAbs;
                    BYTE a = static_cast<BYTE>(25 + std::min(1.0f, std::fabs(v)) * 225);
                    Gdiplus::SolidBrush fb(v >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
                    g.FillRectangle(&fb, cx + 2.0f + px * mc, mapAreaY + 2.0f + py * mc, mc - 0.4f, mc - 0.4f);
                }
        }

        float nnLabelY = mapAreaY + cardH + 10.0f;
        drawStringL(g, graphLabel, fSmall, mapAreaX, nnLabelY, Theme::Gold());
        Gdiplus::RectF nnBox(mapAreaX, nnLabelY + 16.0f, mapAreaW, r.GetBottom() - (nnLabelY + 16.0f) - 12.0f);
        if (nnBox.Height < 90.0f) return;
        fillRoundRect(g, nnBox, 7.0f, Theme::rgb(0x070A10), &border);

        float gCell = std::max(3.5f, std::min(8.5f, std::floor((nnBox.Height - 30.0f) / TetrisConst::ROWS)));
        float gx = nnBox.X + 14.0f, gy = nnBox.Y + (nnBox.Height - gCell * TetrisConst::ROWS) * 0.5f - 4.0f;
        Gdiplus::SolidBrush gBg(Theme::rgb(0x0F1724)), gLock(Theme::rgb(0xE2E8F0));
        for (int py = 0; py < TetrisConst::ROWS; ++py)
            for (int px = 0; px < TetrisConst::COLS; ++px)
                g.FillRectangle(c.grid[py * TetrisConst::COLS + px] > 0.5f ? &gLock : &gBg,
                                gx + px * gCell, gy + py * gCell, gCell - 0.6f, gCell - 0.6f);
        drawStringR(g, L"INPUT", fSmall, Gdiplus::RectF(gx - 6, gy + gCell * TetrisConst::ROWS + 2, gCell * TetrisConst::COLS + 12, 13), Theme::Dim());

        constexpr int N_CONV = C2, N_H1 = 18, N_H2 = 12;
        float x0 = gx + gCell * TetrisConst::COLS + 42.0f, x3 = nnBox.GetRight() - 64.0f;
        if (x3 - x0 < 120.0f) return;
        float xConv = x0, xH1 = x0 + (x3 - x0) * 0.34f, xH2 = x0 + (x3 - x0) * 0.70f, xOut = x3;

        auto makeCol = [&](float cx, int n, float maxStep) {
            std::vector<Gdiplus::PointF> pts(n);
            float step = (n > 1) ? std::min(maxStep, (nnBox.Height - 30.0f) / static_cast<float>(n - 1)) : 0.0f;
            float sy = nnBox.Y + (nnBox.Height - step * static_cast<float>(n - 1)) * 0.5f;
            for (int i = 0; i < n; ++i) pts[i] = Gdiplus::PointF(cx, sy + i * step);
            return pts;
        };

        auto pConv = makeCol(xConv, N_CONV, 24.0f);
        auto pH1 = makeCol(xH1, N_H1, 14.0f);
        auto pH2 = makeCol(xH2, N_H2, 18.0f);
        Gdiplus::PointF pOut(xOut, nnBox.Y + nnBox.Height * 0.5f);

        int idxH1[N_H1], idxH2[N_H2];
        for (int i = 0; i < N_H1; ++i) idxH1[i] = (i * H1) / N_H1;
        for (int i = 0; i < N_H2; ++i) idxH2[i] = (i * H2) / N_H2;

        for (int ch = 0; ch < N_CONV; ++ch) {
            float cy = gy + ((static_cast<float>(ch) + 0.5f) / N_CONV) * (gCell * TetrisConst::ROWS);
            float act = convSummary[ch];
            BYTE a = static_cast<BYTE>(28 + std::fabs(act) * 95);
            Gdiplus::Pen p(act >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133), 0.9f);
            g.DrawLine(&p, gx + gCell * TetrisConst::COLS + 2.0f, cy, pConv[ch].X, pConv[ch].Y);
        }

        const float* d1w = net.params.data() + OFF_D1_W;
        for (int o = 0; o < N_H1; ++o) {
            const float* row = d1w + idxH1[o] * D_IN;
            for (int ch = 0; ch < N_CONV; ++ch) {
                const float* seg = row + ch * HW;
                float avgW = 0.0f;
                for (int k = 0; k < HW; ++k) avgW += seg[k];
                avgW = (avgW / static_cast<float>(HW)) * 12.0f;
                float st = std::fabs(avgW);
                if (st < 0.06f) continue;
                int a = std::min(150, static_cast<int>(16 + st * 90));
                Gdiplus::Pen p(avgW >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                            : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 0.7f);
                g.DrawLine(&p, pConv[ch], pH1[o]);
            }
        }

        const float* d2w = net.params.data() + OFF_D2_W;
        for (int o = 0; o < N_H2; ++o) {
            const float* row = d2w + idxH2[o] * H1;
            for (int i = 0; i < N_H1; ++i) {
                float w = row[idxH1[i]], st = std::fabs(w);
                if (st < 0.14f) continue;
                int a = std::min(185, static_cast<int>(14 + st * std::min(1.0f, std::fabs(c.h1[idxH1[i]]) * 0.6f) * 150));
                Gdiplus::Pen p(w >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                         : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 0.8f);
                g.DrawLine(&p, pH1[i], pH2[o]);
            }
        }

        const float* ow = net.params.data() + OFF_OUT_W;
        for (int i = 0; i < N_H2; ++i) {
            float w = ow[idxH2[i]], st = std::fabs(w);
            if (st < 0.05f) continue;
            int a = std::min(210, static_cast<int>(24 + st * std::min(1.0f, std::fabs(c.h2[idxH2[i]]) * 0.7f) * 170));
            Gdiplus::Pen p(w >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 74, 222, 128)
                                     : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 1.0f);
            g.DrawLine(&p, pH2[i], pOut);
        }

        auto drawNode = [&](const Gdiplus::PointF& pt, float rad, float val, bool outNode = false) {
            BYTE a = static_cast<BYTE>(55 + std::min(1.0f, std::fabs(val)) * 200);
            Gdiplus::Color fill = outNode
                ? (val >= 0.0f ? Gdiplus::Color(a, 74, 222, 128) : Gdiplus::Color(a, 251, 113, 133))
                : (val >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
            Gdiplus::SolidBrush nb(fill);
            g.FillEllipse(&nb, pt.X - rad, pt.Y - rad, rad * 2.0f, rad * 2.0f);
            Gdiplus::Pen np(outNode ? Theme::Gold() : Gdiplus::Color(85, 255, 255, 255), outNode ? 2.0f : 0.9f);
            g.DrawEllipse(&np, pt.X - rad, pt.Y - rad, rad * 2.0f, rad * 2.0f);
        };

        for (int i = 0; i < N_CONV; ++i) drawNode(pConv[i], 5.6f, convSummary[i]);
        for (int i = 0; i < N_H1; ++i) drawNode(pH1[i], 4.2f, std::tanh(c.h1[idxH1[i]] * 0.5f));
        for (int i = 0; i < N_H2; ++i) drawNode(pH2[i], 5.0f, std::tanh(c.h2[idxH2[i]] * 0.5f));
        drawNode(pOut, 10.5f, std::tanh(c.value * 0.15f), true);

        wchar_t valTxt[32];
        std::swprintf(valTxt, 32, L"%+.2f", c.value);
        drawStringL(g, valTxt, fSmall, pOut.X + 14.0f, pOut.Y - 6.0f, Theme::Gold());
        drawStringR(g, L"CONV", fSmall, Gdiplus::RectF(xConv - 20, nnBox.GetBottom() - 16, 40, 13), Theme::Dim());
        drawStringR(g, L"H1", fSmall, Gdiplus::RectF(xH1 - 16, nnBox.GetBottom() - 16, 32, 13), Theme::Dim());
        drawStringR(g, L"H2", fSmall, Gdiplus::RectF(xH2 - 16, nnBox.GetBottom() - 16, 32, 13), Theme::Dim());
        drawStringR(g, L"VALOR", fSmall, Gdiplus::RectF(xOut - 22, nnBox.GetBottom() - 16, 44, 13), Theme::Dim());
    }

    void drawCrackStage(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const CrackLiveRunner& crack,
                        const AppUiState& ui, const Gdiplus::Font& fH2, const Gdiplus::Font& fSub,
                        const Gdiplus::Font& fVal, const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);

        const wchar_t* stageTitle = (ui.mode == AppMode::ProCnn)
            ? L"IA Pro · Cazadora de Tetrises (pozo derecho)"
            : L"IA Supervivencia · Value CNN";
        drawStringL(g, stageTitle, fH2, r.X + 14.0f, r.Y + 9.0f,
                    (ui.mode == AppMode::ProCnn) ? Theme::Green() : Theme::Accent());
        drawStringL(g, L"Contorno punteado = destino elegido · Puntuación NES real (sin puntos por moverse)",
                    fSub, r.X + 14.0f, r.Y + 26.0f, Theme::Muted());

        if (!crack.loaded) {
            drawStringR(g, L"Modelo no encontrado en models/.",
                        fH2, r, Theme::Danger());
            return;
        }

        float cell = std::floor((r.Height - 72.0f) / TetrisConst::ROWS);
        if (cell > 25.0f) cell = 25.0f;
        if (cell < 12.0f) cell = 12.0f;
        float bw = cell * TetrisConst::COLS;
        float bh = cell * TetrisConst::ROWS;
        float bx = r.X + 28.0f;
        float by = r.Y + 52.0f + (r.Height - 62.0f - bh) * 0.5f;

        Gdiplus::RectF frame(bx - 5, by - 5, bw + 10, bh + 10);
        auto bs = (ui.mode == AppMode::ProCnn) ? Theme::Green() : Theme::Accent();
        fillRoundRect(g, frame, 8.0f, Theme::PanelAlt(), &bs, 1.5f);
        drawTetrisBoard(g, crack.game, bx, by, cell, !crack.game.alive, false,
                        crack.currentPlan.targetX, crack.currentPlan.targetY,
                        crack.currentPlan.actions.empty() ? -1 : crack.currentPlan.targetRot);

        float ix = bx + bw + 24.0f;
        float iw = r.GetRight() - ix - 16.0f;
        if (iw < 140.0f) return;

        auto drawStat = [&](float sx, float sy, float sw, const wchar_t* lbl, const std::wstring& val, const Gdiplus::Color& col) {
            Gdiplus::RectF sr(sx, sy, sw, 46.0f);
            fillRoundRect(g, sr, 7.0f, Theme::PanelAlt(), &border);
            drawStringL(g, lbl, fSmall, sx + 10, sy + 6, Theme::Muted());
            drawStringL(g, val, fVal, sx + 10, sy + 22, col);
        };

        wchar_t buf[96];
        float y = by;
        float hw = (iw - 8.0f) * 0.5f;
        std::swprintf(buf, 96, L"%d", crack.game.score);
        drawStat(ix, y, iw, L"PUNTAJE NES (40/100/300/1200 × NIVEL+1)", buf, Theme::Gold());
        y += 54.0f;
        std::swprintf(buf, 96, L"%d  (grav %d)", crack.game.level, crack.game.gravityInterval);
        drawStat(ix, y, hw, L"NIVEL / CAÍDA", buf, Theme::Violet());
        std::swprintf(buf, 96, L"%d%%", crack.game.getTetrisRatePercent());
        drawStat(ix + hw + 8.0f, y, hw, L"TETRIS RATE", buf, Theme::Green());
        y += 54.0f;
        std::swprintf(buf, 96, L"%d", crack.game.linesCleared);
        drawStat(ix, y, hw, L"LÍNEAS", buf, Theme::Green());
        std::swprintf(buf, 96, L"%d", crack.game.piecesLocked);
        drawStat(ix + hw + 8.0f, y, hw, L"PIEZAS", buf, Theme::Accent());

        // Desglose profesional de jugadas
        y += 54.0f;
        Gdiplus::RectF brkBox(ix, y, iw, 64.0f);
        fillRoundRect(g, brkBox, 7.0f, Theme::PanelAlt(), &border);
        drawStringL(g, L"DESGLOSE DE LÍNEAS BORRADAS", fSmall, ix + 10, y + 6, Theme::Muted());
        std::swprintf(buf, 96, L"1L: %d    2L: %d    3L: %d",
                      crack.game.lineEvents[1], crack.game.lineEvents[2], crack.game.lineEvents[3]);
        drawStringL(g, buf, fSmall, ix + 10, y + 25, Theme::Text());
        std::swprintf(buf, 96, L"4L TETRIS: %d    B2B Racha: %d",
                      crack.game.lineEvents[4], crack.game.tetrisChain);
        drawStringL(g, buf, fVal, ix + 10, y + 41, Theme::Gold());

        // Siguiente pieza + tecla actual
        y += 72.0f;
        Gdiplus::RectF npBox(ix, y, iw, 68.0f);
        fillRoundRect(g, npBox, 7.0f, Theme::PanelAlt(), &border);
        drawStringL(g, L"SIGUIENTE PIEZA", fSmall, ix + 10, y + 6, Theme::Muted());
        int nt = crack.game.nextType;
        Gdiplus::SolidBrush nb(Theme::rgb(TetrisConst::PIECE_COLORS[nt % 7]));
        for (int i = 0; i < 4; ++i) {
            const auto& off = TetrisConst::SHAPES[nt][0][i];
            g.FillRectangle(&nb, ix + 14.0f + off.dx * 11.0f, y + 22.0f + off.dy * 10.0f, 9.5f, 8.8f);
        }
        drawStringL(g, L"ACCIÓN ACTUAL", fSmall, ix + iw * 0.52f, y + 6, Theme::Muted());
        std::swprintf(buf, 96, L"%s  %s", TetrisConst::ACTION_SYMBOLS[crack.game.lastAction],
                      TetrisConst::ACTION_NAMES[crack.game.lastAction]);
        drawStringL(g, buf, fVal, ix + iw * 0.52f, y + 28, Theme::Gold());

        // Secuencia de teclas frame a frame
        y += 76.0f;
        if (y + 52.0f < r.GetBottom()) {
            Gdiplus::RectF qBox(ix, y, iw, 56.0f);
            fillRoundRect(g, qBox, 7.0f, Theme::PanelAlt(), &border);
            drawStringL(g, L"COLA DE TECLAS FRAME A FRAME", fSmall, ix + 10, y + 6, Theme::Muted());
            std::wstring seqStr;
            size_t start = (crack.planStep > 0) ? crack.planStep - 1 : 0;
            for (size_t i = start; i < crack.currentPlan.actions.size() && i < start + 14; ++i) {
                seqStr += TetrisConst::ACTION_SYMBOLS[crack.currentPlan.actions[i]];
                seqStr += L" ";
            }
            if (seqStr.empty()) seqStr = L"·";
            drawStringL(g, seqStr, fVal, ix + 10, y + 26, Theme::Accent());
        }

        // Resumen récord en vivo
        y += 64.0f;
        if (y + 38.0f < r.GetBottom()) {
            Gdiplus::RectF infoB(ix, y, iw, r.GetBottom() - y - 12.0f);
            fillRoundRect(g, infoB, 7.0f, Theme::rgb(0x0B1512), &border);
            std::swprintf(buf, 96, L"Récord: %d pts | %dL | %d%% Tetris | Partida #%d",
                          crack.bestScore, crack.bestLines, crack.bestTetrisRate, crack.gamesPlayed + 1);
            drawStringR(g, buf, fSmall, infoB, Theme::Green());
        }
    }

    void drawCrackBrainInspector(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const CrackLiveRunner& crack,
                                 const Gdiplus::Font& fH2, const Gdiplus::Font& fSub, const Gdiplus::Font& fSmall,
                                 const Gdiplus::Font&, const Gdiplus::Font&) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);

        drawStringL(g, L"Red Neuronal en vivo (TetrisValueCNN)", fH2, r.X + 12.0f, r.Y + 9.0f, Theme::Text());
        drawStringL(g, L"Mapas convolucionales 3×3 y grafo denso ponderado (+peso celeste / −peso coral)",
                    fSub, r.X + 12.0f, r.Y + 26.0f, Theme::Muted());

        if (!crack.loaded) return;
        const auto& net = crack.valueNet;
        const auto& c = net.lastCache;

        // Fila superior: 8 mapas de características Conv2 (10x20)
        float mapAreaX = r.X + 12.0f;
        float mapAreaY = r.Y + 48.0f;
        float mapAreaW = r.Width - 24.0f;
        drawStringL(g, L"MAPAS CONV2 (8 × 10×20)", fSmall, mapAreaX, mapAreaY, Theme::Accent());
        mapAreaY += 15.0f;

        const float gap = 6.0f;
        float maxCardW = (mapAreaW - gap * 7.0f) / 8.0f;
        float mcW = (maxCardW - 4.0f) / TetrisConst::COLS;
        float mcH = 104.0f / TetrisConst::ROWS;
        float mc = (mcW < mcH) ? mcW : mcH;
        if (mc < 2.5f) mc = 2.5f;
        float cardW = mc * TetrisConst::COLS + 4.0f;
        float cardH = mc * TetrisConst::ROWS + 4.0f;
        float ox = mapAreaX + (mapAreaW - (8.0f * cardW + 7.0f * gap)) * 0.5f;

        float convSummary[ValConst::C2]{};
        for (int ch = 0; ch < ValConst::C2; ++ch) {
            float cx = ox + ch * (cardW + gap);
            float cy = mapAreaY;
            fillRoundRect(g, Gdiplus::RectF(cx, cy, cardW, cardH), 3.0f, Theme::rgb(0x06090F), &border);

            const float* feat = c.denseIn.data() + ch * ValConst::HW;
            float maxAbs = 0.01f;
            float sumAct = 0.0f;
            for (int i = 0; i < ValConst::HW; ++i) {
                float av = std::fabs(feat[i]);
                if (av > maxAbs) maxAbs = av;
                sumAct += feat[i];
            }
            convSummary[ch] = std::tanh(sumAct / 60.0f);
            for (int py = 0; py < TetrisConst::ROWS; ++py) {
                for (int px = 0; px < TetrisConst::COLS; ++px) {
                    float v = feat[py * TetrisConst::COLS + px] / maxAbs;
                    BYTE a = static_cast<BYTE>(25 + std::min(1.0f, std::fabs(v)) * 225);
                    Gdiplus::SolidBrush fb((v >= 0.0f) ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
                    g.FillRectangle(&fb, cx + 2.0f + px * mc, cy + 2.0f + py * mc, mc - 0.4f, mc - 0.4f);
                }
            }
        }

        // Sección principal: grafo conectado de la red neuronal
        float nnLabelY = mapAreaY + cardH + 10.0f;
        drawStringL(g, L"GRAFO DE LA RED (INPUT 10×20 → CONV[8] → H1[96→18] → H2[48→12] → VALOR)", fSmall, mapAreaX, nnLabelY, Theme::Gold());
        Gdiplus::RectF nnBox(mapAreaX, nnLabelY + 16.0f, mapAreaW, r.GetBottom() - (nnLabelY + 16.0f) - 12.0f);
        if (nnBox.Height < 90.0f) return;
        fillRoundRect(g, nnBox, 7.0f, Theme::rgb(0x070A10), &border);

        // Entrada 10x20 a la izquierda
        float gCell = std::min(8.5f, std::floor((nnBox.Height - 30.0f) / TetrisConst::ROWS));
        if (gCell < 3.5f) gCell = 3.5f;
        float gx = nnBox.X + 14.0f;
        float gy = nnBox.Y + (nnBox.Height - gCell * TetrisConst::ROWS) * 0.5f - 4.0f;
        Gdiplus::SolidBrush gBg(Theme::rgb(0x0F1724)), gLock(Theme::rgb(0xE2E8F0));
        for (int py = 0; py < TetrisConst::ROWS; ++py) {
            for (int px = 0; px < TetrisConst::COLS; ++px) {
                float v = c.grid[py * TetrisConst::COLS + px];
                g.FillRectangle(v > 0.5f ? &gLock : &gBg, gx + px * gCell, gy + py * gCell, gCell - 0.6f, gCell - 0.6f);
            }
        }
        drawStringR(g, L"INPUT", fSmall, Gdiplus::RectF(gx - 6, gy + gCell * TetrisConst::ROWS + 2, gCell * TetrisConst::COLS + 12, 13), Theme::Dim());

        // Columnas del grafo
        constexpr int N_CONV = ValConst::C2;
        constexpr int N_H1 = 18;
        constexpr int N_H2 = 12;
        float x0 = gx + gCell * TetrisConst::COLS + 42.0f;
        float x3 = nnBox.GetRight() - 64.0f;
        float span = x3 - x0;
        if (span < 120.0f) return;
        float xConv = x0;
        float xH1 = x0 + span * 0.34f;
        float xH2 = x0 + span * 0.70f;
        float xOut = x3;

        auto makeCol = [&](float cx, int n, float maxStep) {
            std::vector<Gdiplus::PointF> pts(n);
            float usable = nnBox.Height - 30.0f;
            float step = (n > 1) ? std::min(maxStep, usable / static_cast<float>(n - 1)) : 0.0f;
            float sy = nnBox.Y + (nnBox.Height - step * static_cast<float>(n - 1)) * 0.5f;
            for (int i = 0; i < n; ++i) pts[i] = Gdiplus::PointF(cx, sy + i * step);
            return pts;
        };

        auto pConv = makeCol(xConv, N_CONV, 24.0f);
        auto pH1 = makeCol(xH1, N_H1, 14.0f);
        auto pH2 = makeCol(xH2, N_H2, 18.0f);
        Gdiplus::PointF pOut(xOut, nnBox.Y + nnBox.Height * 0.5f);

        // Índices muestreados reales de H1 (96) y H2 (48)
        int idxH1[N_H1], idxH2[N_H2];
        for (int i = 0; i < N_H1; ++i) idxH1[i] = (i * ValConst::H1) / N_H1;
        for (int i = 0; i < N_H2; ++i) idxH2[i] = (i * ValConst::H2) / N_H2;

        // Conexiones Input -> Conv
        for (int ch = 0; ch < N_CONV; ++ch) {
            float cy = gy + ((static_cast<float>(ch) + 0.5f) / N_CONV) * (gCell * TetrisConst::ROWS);
            float act = convSummary[ch];
            BYTE a = static_cast<BYTE>(28 + std::fabs(act) * 95);
            Gdiplus::Pen p(act >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133), 0.9f);
            g.DrawLine(&p, gx + gCell * TetrisConst::COLS + 2.0f, cy, pConv[ch].X, pConv[ch].Y);
        }

        // Conexiones reales Conv -> H1 (peso promedio por canal hacia cada neurona H1)
        const float* d1w = net.params.data() + TetrisValueCNN::OFF_D1_W;
        for (int o = 0; o < N_H1; ++o) {
            int realO = idxH1[o];
            const float* row = d1w + realO * ValConst::D_IN;
            for (int ch = 0; ch < N_CONV; ++ch) {
                const float* seg = row + ch * ValConst::HW;
                float avgW = 0.0f;
                for (int k = 0; k < ValConst::HW; ++k) avgW += seg[k];
                avgW = (avgW / static_cast<float>(ValConst::HW)) * 12.0f;
                float st = std::fabs(avgW);
                if (st < 0.06f) continue;
                int a = std::min(150, static_cast<int>(16 + st * 90));
                Gdiplus::Pen p(avgW >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                            : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133),
                               std::min(1.8f, 0.45f + st * 0.65f));
                g.DrawLine(&p, pConv[ch], pH1[o]);
            }
        }

        // Conexiones reales H1 -> H2
        const float* d2w = net.params.data() + TetrisValueCNN::OFF_D2_W;
        for (int o = 0; o < N_H2; ++o) {
            int realO = idxH2[o];
            const float* row = d2w + realO * ValConst::H1;
            for (int i = 0; i < N_H1; ++i) {
                int realI = idxH1[i];
                float w = row[realI];
                float st = std::fabs(w);
                if (st < 0.14f) continue;
                float sig = st * std::min(1.0f, std::fabs(c.h1[realI]) * 0.6f);
                int a = std::min(185, static_cast<int>(14 + sig * 150));
                Gdiplus::Pen p(w >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                         : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133),
                               std::min(2.0f, 0.45f + st * 1.1f));
                g.DrawLine(&p, pH1[i], pH2[o]);
            }
        }

        // Conexiones reales H2 -> Valor de salida
        const float* ow = net.params.data() + TetrisValueCNN::OFF_OUT_W;
        for (int i = 0; i < N_H2; ++i) {
            int realI = idxH2[i];
            float w = ow[realI];
            float st = std::fabs(w);
            if (st < 0.05f) continue;
            float sig = st * std::min(1.0f, std::fabs(c.h2[realI]) * 0.7f);
            int a = std::min(210, static_cast<int>(24 + sig * 170));
            Gdiplus::Pen p(w >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 74, 222, 128)
                                     : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133),
                           std::min(2.4f, 0.6f + st * 1.4f));
            g.DrawLine(&p, pH2[i], pOut);
        }

        auto drawNode = [&](const Gdiplus::PointF& pt, float rad, float val, bool outNode = false) {
            float m = std::min(1.0f, std::fabs(val));
            BYTE a = static_cast<BYTE>(55 + m * 200);
            Gdiplus::Color fill = outNode
                ? (val >= 0.0f ? Gdiplus::Color(a, 74, 222, 128) : Gdiplus::Color(a, 251, 113, 133))
                : (val >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
            Gdiplus::SolidBrush nb(fill);
            g.FillEllipse(&nb, pt.X - rad, pt.Y - rad, rad * 2.0f, rad * 2.0f);
            Gdiplus::Pen np(outNode ? Theme::Gold() : Gdiplus::Color(85, 255, 255, 255), outNode ? 2.0f : 0.9f);
            g.DrawEllipse(&np, pt.X - rad, pt.Y - rad, rad * 2.0f, rad * 2.0f);
        };

        for (int i = 0; i < N_CONV; ++i) drawNode(pConv[i], 5.6f, convSummary[i]);
        for (int i = 0; i < N_H1; ++i) drawNode(pH1[i], 4.2f, std::tanh(c.h1[idxH1[i]] * 0.5f));
        for (int i = 0; i < N_H2; ++i) drawNode(pH2[i], 5.0f, std::tanh(c.h2[idxH2[i]] * 0.5f));
        drawNode(pOut, 10.5f, std::tanh(c.value * 0.15f), true);

        wchar_t valTxt[32];
        std::swprintf(valTxt, 32, L"%+.2f", c.value);
        drawStringL(g, valTxt, fSmall, pOut.X + 14.0f, pOut.Y - 6.0f, Theme::Gold());
        drawStringR(g, L"CONV", fSmall, Gdiplus::RectF(xConv - 20, nnBox.GetBottom() - 16, 40, 13), Theme::Dim());
        drawStringR(g, L"H1", fSmall, Gdiplus::RectF(xH1 - 16, nnBox.GetBottom() - 16, 32, 13), Theme::Dim());
        drawStringR(g, L"H2", fSmall, Gdiplus::RectF(xH2 - 16, nnBox.GetBottom() - 16, 32, 13), Theme::Dim());
        drawStringR(g, L"VALOR", fSmall, Gdiplus::RectF(xOut - 22, nnBox.GetBottom() - 16, 44, 13), Theme::Dim());
    }

    void drawPolicyStage(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const PolicyCnnLiveRunner& policy,
                         const AppUiState&, const Gdiplus::Font& fH2, const Gdiplus::Font& fSub,
                         const Gdiplus::Font& fVal, const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, L"Frame CNN directa (←/→/↻/↓ sin planificador)", fH2, r.X + 14.0f, r.Y + 9.0f, Theme::Accent());
        drawStringL(g, L"Compara cómo juega una CNN pura de 1 solo frame frente a IA Crack (Valor CNN)",
                    fSub, r.X + 14.0f, r.Y + 26.0f, Theme::Muted());

        if (!policy.loaded) {
            drawStringR(g, L"No se encontró mejor_cerebro.tne. Ejecuta trainer.exe para entrenarlo.",
                        fH2, r, Theme::Danger());
            return;
        }

        float cell = std::floor((r.Height - 72.0f) / TetrisConst::ROWS);
        if (cell > 25.0f) cell = 25.0f;
        float bw = cell * TetrisConst::COLS;
        float bh = cell * TetrisConst::ROWS;
        float bx = r.X + 28.0f;
        float by = r.Y + 52.0f + (r.Height - 62.0f - bh) * 0.5f;

        Gdiplus::RectF frame(bx - 5, by - 5, bw + 10, bh + 10);
        auto bs = Theme::Accent();
        fillRoundRect(g, frame, 8.0f, Theme::PanelAlt(), &bs, 1.5f);
        drawTetrisBoard(g, policy.game, bx, by, cell, !policy.game.alive, true);

        float ix = bx + bw + 24.0f;
        float iw = r.GetRight() - ix - 16.0f;
        wchar_t buf[64];
        std::swprintf(buf, 64, L"Líneas: %d  (récord: %dL)", policy.game.linesCleared, policy.bestLines);
        drawStringL(g, buf, fVal, ix, by + 10, Theme::Green());
        std::swprintf(buf, 64, L"Piezas: %d  (récord: %dp)", policy.game.piecesLocked, policy.bestPieces);
        drawStringL(g, buf, fVal, ix, by + 36, Theme::Accent());
        std::swprintf(buf, 64, L"Partida #%d", policy.gamesPlayed + 1);
        drawStringL(g, buf, fSub, ix, by + 64, Theme::Muted());

        // Probabilidades softmax en vivo
        float ay = by + 104.0f;
        Gdiplus::RectF aBox(ix, ay, iw, 160.0f);
        fillRoundRect(g, aBox, 7.0f, Theme::PanelAlt(), &border);
        drawStringL(g, L"PROBABILIDADES SOFTMAX EN VIVO", fSmall, ix + 10, ay + 8, Theme::Muted());
        for (int k = 0; k < TetrisConst::ACT_COUNT; ++k) {
            float ry = ay + 30.0f + k * 24.0f;
            float p = policy.net.lastCache.probs[k];
            bool chosen = (k == policy.game.lastAction);
            drawStringL(g, TetrisConst::ACTION_SYMBOLS[k], fVal, ix + 10, ry - 2, chosen ? Theme::Gold() : Theme::Muted());
            Gdiplus::SolidBrush trk(Theme::rgb(0x182233));
            g.FillRectangle(&trk, ix + 34.0f, ry + 3.0f, iw - 92.0f, 10.0f);
            Gdiplus::SolidBrush fl(chosen ? Theme::Gold() : Theme::Accent());
            g.FillRectangle(&fl, ix + 34.0f, ry + 3.0f, (iw - 92.0f) * p, 10.0f);
            std::swprintf(buf, 64, L"%3.0f%%", p * 100.0f);
            drawStringR(g, buf, fSmall, Gdiplus::RectF(ix + iw - 52, ry - 1, 42, 18), chosen ? Theme::Gold() : Theme::Text(), Gdiplus::StringAlignmentFar);
        }
    }

    void drawPolicyBrainInspector(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const PolicyCnnLiveRunner& policy,
                                  const Gdiplus::Font& fH2, const Gdiplus::Font& fSub, const Gdiplus::Font& fSmall,
                                  const Gdiplus::Font&, const Gdiplus::Font&) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, L"Red Neuronal en vivo (TetrisCNN)", fH2, r.X + 12.0f, r.Y + 9.0f, Theme::Text());
        drawStringL(g, L"Mapas Conv2 (sin MaxPool) y grafo denso hacia las 5 acciones", fSub, r.X + 12.0f, r.Y + 26.0f, Theme::Muted());
        if (!policy.loaded) return;

        const auto& net = policy.net;
        const auto& c = net.lastCache;
        float mx = r.X + 12.0f, my = r.Y + 48.0f, mw = r.Width - 24.0f;
        drawStringL(g, L"MAPAS CONV2 (6 × 10×20)", fSmall, mx, my, Theme::Accent());
        my += 15.0f;

        const float gap = 8.0f;
        float maxCardW = (mw - gap * 5.0f) / 6.0f;
        float mcW = (maxCardW - 4.0f) / TetrisConst::COLS;
        float mcH = 104.0f / TetrisConst::ROWS;
        float mc = (mcW < mcH) ? mcW : mcH;
        if (mc < 2.5f) mc = 2.5f;
        float cardW = mc * TetrisConst::COLS + 4.0f;
        float cardH = mc * TetrisConst::ROWS + 4.0f;
        float ox = mx + (mw - (6.0f * cardW + 5.0f * gap)) * 0.5f;

        float convSummary[CrackConst::C2]{};
        for (int k = 0; k < CrackConst::C2; ++k) {
            float cx = ox + k * (cardW + gap);
            fillRoundRect(g, Gdiplus::RectF(cx, my, cardW, cardH), 3.0f, Theme::rgb(0x06090F), &border);
            const float* feat = c.denseIn.data() + k * CrackConst::HW;
            float maxAbs = 0.01f, sumAct = 0.0f;
            for (int i = 0; i < CrackConst::HW; ++i) { maxAbs = std::max(maxAbs, std::fabs(feat[i])); sumAct += feat[i]; }
            convSummary[k] = std::tanh(sumAct / 60.0f);
            for (int py = 0; py < TetrisConst::ROWS; ++py)
                for (int px = 0; px < TetrisConst::COLS; ++px) {
                    float v = feat[py * TetrisConst::COLS + px] / maxAbs;
                    BYTE a = static_cast<BYTE>(25 + std::min(1.0f, std::fabs(v)) * 225);
                    Gdiplus::SolidBrush fb((v >= 0.0f) ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
                    g.FillRectangle(&fb, cx + 2.0f + px * mc, my + 2.0f + py * mc, mc - 0.4f, mc - 0.4f);
                }
        }

        // Grafo conectado Conv -> H1 -> H2 -> 5 acciones
        float nnLabelY = my + cardH + 10.0f;
        drawStringL(g, L"GRAFO DE LA RED (INPUT → CONV[6] → H1[128→18] → H2[64→12] → 5 TECLAS)", fSmall, mx, nnLabelY, Theme::Gold());
        Gdiplus::RectF nnBox(mx, nnLabelY + 16.0f, mw, r.GetBottom() - (nnLabelY + 16.0f) - 12.0f);
        if (nnBox.Height < 90.0f) return;
        fillRoundRect(g, nnBox, 7.0f, Theme::rgb(0x070A10), &border);

        constexpr int N_CONV = CrackConst::C2;
        constexpr int N_H1 = 18;
        constexpr int N_H2 = 12;
        constexpr int N_OUT = CrackConst::OUT_SZ;
        float xConv = nnBox.X + 28.0f;
        float xOut = nnBox.GetRight() - 48.0f;
        float span = xOut - xConv;
        float xH1 = xConv + span * 0.34f;
        float xH2 = xConv + span * 0.70f;

        auto makeCol = [&](float cx, int n, float maxStep) {
            std::vector<Gdiplus::PointF> pts(n);
            float usable = nnBox.Height - 30.0f;
            float step = (n > 1) ? std::min(maxStep, usable / static_cast<float>(n - 1)) : 0.0f;
            float sy = nnBox.Y + (nnBox.Height - step * static_cast<float>(n - 1)) * 0.5f;
            for (int i = 0; i < n; ++i) pts[i] = Gdiplus::PointF(cx, sy + i * step);
            return pts;
        };

        auto pConv = makeCol(xConv, N_CONV, 28.0f);
        auto pH1 = makeCol(xH1, N_H1, 14.0f);
        auto pH2 = makeCol(xH2, N_H2, 18.0f);
        auto pOut = makeCol(xOut, N_OUT, 32.0f);

        int idxH1[N_H1], idxH2[N_H2];
        for (int i = 0; i < N_H1; ++i) idxH1[i] = (i * CrackConst::H1) / N_H1;
        for (int i = 0; i < N_H2; ++i) idxH2[i] = (i * CrackConst::H2) / N_H2;

        const float* d1w = net.params.data() + TetrisCNN::OFF_D1_W;
        for (int o = 0; o < N_H1; ++o) {
            const float* row = d1w + idxH1[o] * CrackConst::DENSE_IN;
            for (int ch = 0; ch < N_CONV; ++ch) {
                float avgW = 0.0f;
                const float* seg = row + ch * CrackConst::HW;
                for (int k = 0; k < CrackConst::HW; ++k) avgW += seg[k];
                avgW = (avgW / static_cast<float>(CrackConst::HW)) * 12.0f;
                float st = std::fabs(avgW);
                if (st < 0.05f) continue;
                int a = std::min(150, static_cast<int>(16 + st * 95));
                Gdiplus::Pen p(avgW >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                            : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 0.7f);
                g.DrawLine(&p, pConv[ch], pH1[o]);
            }
        }

        const float* d2w = net.params.data() + TetrisCNN::OFF_D2_W;
        for (int o = 0; o < N_H2; ++o) {
            const float* row = d2w + idxH2[o] * CrackConst::H1;
            for (int i = 0; i < N_H1; ++i) {
                float w = row[idxH1[i]];
                float st = std::fabs(w);
                if (st < 0.14f) continue;
                int a = std::min(175, static_cast<int>(14 + st * std::min(1.0f, std::fabs(c.h1[idxH1[i]]) * 0.6f) * 145));
                Gdiplus::Pen p(w >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                         : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 0.75f);
                g.DrawLine(&p, pH1[i], pH2[o]);
            }
        }

        const float* ow = net.params.data() + TetrisCNN::OFF_OUT_W;
        for (int o = 0; o < N_OUT; ++o) {
            const float* row = ow + o * CrackConst::H2;
            for (int i = 0; i < N_H2; ++i) {
                float w = row[idxH2[i]];
                float st = std::fabs(w);
                if (st < 0.10f) continue;
                int a = std::min(200, static_cast<int>(20 + st * std::min(1.0f, std::fabs(c.h2[idxH2[i]]) * 0.7f) * 165));
                Gdiplus::Pen p(w >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                         : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 0.9f);
                g.DrawLine(&p, pH2[i], pOut[o]);
            }
        }

        auto drawNode = [&](const Gdiplus::PointF& pt, float rad, float val, bool chosen = false) {
            BYTE a = static_cast<BYTE>(55 + std::min(1.0f, std::fabs(val)) * 200);
            Gdiplus::SolidBrush nb(val >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
            g.FillEllipse(&nb, pt.X - rad, pt.Y - rad, rad * 2.0f, rad * 2.0f);
            Gdiplus::Pen np(chosen ? Theme::Gold() : Gdiplus::Color(85, 255, 255, 255), chosen ? 2.0f : 0.85f);
            g.DrawEllipse(&np, pt.X - rad, pt.Y - rad, rad * 2.0f, rad * 2.0f);
        };

        for (int i = 0; i < N_CONV; ++i) drawNode(pConv[i], 5.6f, convSummary[i]);
        for (int i = 0; i < N_H1; ++i) drawNode(pH1[i], 4.2f, std::tanh(c.h1[idxH1[i]] * 0.5f));
        for (int i = 0; i < N_H2; ++i) drawNode(pH2[i], 5.0f, std::tanh(c.h2[idxH2[i]] * 0.5f));
        for (int i = 0; i < N_OUT; ++i) {
            bool chosen = (i == policy.game.lastAction);
            drawNode(pOut[i], 7.0f, c.probs[i], chosen);
            drawStringL(g, TetrisConst::ACTION_SYMBOLS[i], fSmall, pOut[i].X + 12.0f, pOut[i].Y - 6.0f,
                        chosen ? Theme::Gold() : Theme::Muted());
        }
    }

    void drawPopulationPanel(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const EvolutionManager& evo,
                             const AppUiState& ui, const Gdiplus::Font& fH2, const Gdiplus::Font& fSub,
                             const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, L"Población en vivo (Evolución desde Gen 1)", fH2, r.X + 12.0f, r.Y + 9.0f, Theme::Text());
        drawStringL(g, L"Clic en cualquier tablero para inspeccionar su cerebro · Dorado = líder · Punto azul = élite",
                    fSub, r.X + 12.0f, r.Y + 26.0f, Theme::Muted());

        const float areaX = r.X + 10.0f, areaY = r.Y + 46.0f;
        const float areaW = r.Width - 20.0f, areaH = r.Height - 56.0f;
        const int count = static_cast<int>(evo.agents.size());
        const float gap = 7.0f, headH = 15.0f;

        int bestCols = 9;
        float bestCell = 3.0f;
        for (int cols = 4; cols <= 12; ++cols) {
            int rows = (count + cols - 1) / cols;
            float cellW = ((areaW - gap * (cols - 1)) / cols - 6.0f) / TetrisConst::COLS;
            float cellH = ((areaH - gap * (rows - 1)) / rows - headH - 6.0f) / TetrisConst::ROWS;
            float cell = (cellW < cellH) ? cellW : cellH;
            if (cell > bestCell) { bestCell = cell; bestCols = cols; }
        }

        float cell = std::max(3.0f, std::floor(bestCell));
        int rows = (count + bestCols - 1) / bestCols;
        float cardW = TetrisConst::COLS * cell + 6.0f;
        float cardH = TetrisConst::ROWS * cell + headH + 6.0f;
        float ox = areaX + (areaW - (bestCols * cardW + (bestCols - 1) * gap)) * 0.5f;
        float oy = areaY + (areaH - (rows * cardH + (rows - 1) * gap)) * 0.5f;

        for (int i = 0; i < count; ++i) {
            const Agent& a = evo.agents[i];
            float cx = ox + (i % bestCols) * (cardW + gap);
            float cy = oy + (i / bestCols) * (cardH + gap);
            Gdiplus::RectF card(cx, cy, cardW, cardH);
            boardHitboxes.push_back({i, card});

            bool isLeader = (i == evo.leaderIndex);
            bool isIns = (i == ui.inspectedIndex);
            Gdiplus::Color cBorder = a.game.alive ? Theme::rgb(0x1F2A3C) : Theme::rgb(0x141B27);
            float bw = 1.0f;
            if (isIns) { cBorder = Theme::Accent(); bw = 2.0f; }
            else if (isLeader) { cBorder = Theme::Gold(); bw = 1.8f; }
            else if (i == ui.hoverAgent) { cBorder = Theme::rgb(0x7DD3FC); bw = 1.5f; }

            fillRoundRect(g, card, 4.0f, a.game.alive ? Theme::rgb(0x0D131D) : Theme::rgb(0x080C12), &cBorder, bw);
            wchar_t idTxt[16];
            std::swprintf(idTxt, 16, L"#%02d", a.id);
            drawStringL(g, idTxt, fSmall, cx + 4.0f, cy + 2.0f, isLeader ? Theme::Gold() : (a.game.alive ? Theme::Text() : Theme::Dim()));
            drawStringR(g, a.game.alive ? TetrisConst::ACTION_SYMBOLS[a.lastAction] : L"×", fSmall,
                        Gdiplus::RectF(cx + cardW - 22.0f, cy + 1.0f, 18.0f, headH),
                        a.game.alive ? Theme::Accent() : Theme::Dim(), Gdiplus::StringAlignmentFar);
            drawTetrisBoard(g, a.game, cx + 3.0f, cy + headH + 2.0f, cell, !a.game.alive, false);
        }
    }

    void drawHumanPanel(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const TetrisGame& hg,
                        const Gdiplus::Font& fH2, const Gdiplus::Font& fSub, const Gdiplus::Font& fVal,
                        const Gdiplus::Font& fBtn, const AppUiState& ui) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, L"Modo Jugador · Mismas reglas físicas que la IA", fH2, r.X + 14.0f, r.Y + 10.0f, Theme::Text());

        float cell = std::floor((r.Height - 78.0f) / TetrisConst::ROWS);
        if (cell > 24.0f) cell = 24.0f;
        float bw = cell * TetrisConst::COLS, bh = cell * TetrisConst::ROWS;
        float bx = r.X + 38.0f, by = r.Y + (r.Height - bh) * 0.5f + 12.0f;

        auto bs = Theme::BorderStrong();
        fillRoundRect(g, Gdiplus::RectF(bx - 5, by - 5, bw + 10, bh + 10), 7.0f, Theme::PanelAlt(), &bs);
        drawTetrisBoard(g, hg, bx, by, cell, !hg.alive, true);
        if (!hg.alive) drawStringR(g, L"FIN DEL JUEGO", fH2, Gdiplus::RectF(bx, by + bh * 0.4f, bw, 30), Theme::Danger());

        float ix = bx + bw + 28.0f, iy = by + 10.0f;
        wchar_t buf[64];
        std::swprintf(buf, 64, L"Puntaje: %d", hg.score);
        drawStringL(g, buf, fVal, ix, iy + 24, Theme::Gold());
        std::swprintf(buf, 64, L"Líneas:  %d", hg.linesCleared);
        drawStringL(g, buf, fVal, ix, iy + 50, Theme::Green());
        std::swprintf(buf, 64, L"Piezas:  %d", hg.piecesLocked);
        drawStringL(g, buf, fVal, ix, iy + 76, Theme::Accent());
        drawStringL(g, L"←/→ Mover · ↑/Z Rotar · ↓ Bajar · Espacio Soltar", fSub, ix, iy + 122, Theme::Muted());

        float bX = ix;
        addButton(g, bX, iy + 160, 114, 30, ButtonId::HumanRestart, L"Nueva partida", fBtn, ui, true);
        addButton(g, bX, iy + 160, 108, 30, ButtonId::HumanExit, L"Ver IA Crack", fBtn, ui);
    }

    void drawInspectorPanel(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const EvolutionManager& evo,
                            int inspectIdx, const AppUiState& ui, const Gdiplus::Font& fH2,
                            const Gdiplus::Font& fSub, const Gdiplus::Font& fSmall,
                            const Gdiplus::Font& fMono, const Gdiplus::Font& fMonoBold) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        const Agent& ag = evo.agents[inspectIdx];
        wchar_t title[64];
        std::swprintf(title, 64, L"Cerebro en vivo · Agente #%02d", ag.id);
        drawStringL(g, title, fH2, r.X + 12.0f, r.Y + 9.0f, Theme::Text());
        drawStringL(g, ui.followBest ? L"Siguiendo al líder vivo" : L"Fijado manualmente", fSub, r.X + 12.0f, r.Y + 26.0f, Theme::Muted());

        float topY = r.Y + 46.0f;
        float topH = std::min(250.0f, (r.Height - 56.0f) * 0.56f);
        float fCell = std::max(7.0f, std::floor((topH - 10.0f) / TetrisConst::ROWS));
        float fbW = fCell * TetrisConst::COLS, fbH = fCell * TetrisConst::ROWS;
        Gdiplus::RectF fbBox(r.X + 12.0f, topY, fbW + 8.0f, fbH + 8.0f);
        auto bs = Theme::BorderStrong();
        fillRoundRect(g, fbBox, 6.0f, Theme::PanelAlt(), &bs);
        drawTetrisBoard(g, ag.game, fbBox.X + 4.0f, fbBox.Y + 4.0f, fCell, !ag.game.alive, true);

        float tx = fbBox.GetRight() + 12.0f, tw = r.GetRight() - tx - 12.0f;
        wchar_t buf[64];
        std::swprintf(buf, 64, L"Fit: %.0f  |  %dL  |  %dp", ag.game.fitness, ag.game.linesCleared, ag.game.piecesLocked);
        drawStringL(g, buf, fMonoBold, tx, topY + 6, Theme::Gold());
        for (int k = 0; k < TetrisConst::ACT_COUNT; ++k) {
            float ry = topY + 42.0f + k * 24.0f;
            float norm = std::max(0.0f, std::min(1.0f, (ag.lastOutputs[k] + 1.0f) * 0.5f));
            bool chosen = (k == ag.lastAction);
            drawStringL(g, TetrisConst::ACTION_SYMBOLS[k], fMono, tx, ry, chosen ? Theme::Gold() : Theme::Muted());
            Gdiplus::SolidBrush trk(Theme::rgb(0x182233));
            g.FillRectangle(&trk, tx + 22.0f, ry + 4.0f, tw - 70.0f, 9.0f);
            Gdiplus::SolidBrush fl(chosen ? Theme::Gold() : Theme::Accent());
            g.FillRectangle(&fl, tx + 22.0f, ry + 4.0f, (tw - 70.0f) * norm, 9.0f);
            std::swprintf(buf, 64, L"%+.2f", ag.lastOutputs[k]);
            drawStringR(g, buf, fSmall, Gdiplus::RectF(tx + tw - 44, ry, 44, 16), chosen ? Theme::Gold() : Theme::Muted(), Gdiplus::StringAlignmentFar);
        }

        // Grafo completo de la red neuronal en evolución (Input 10x20 -> 24 -> 12 -> 5)
        float nnY = fbBox.GetBottom() + 12.0f;
        Gdiplus::RectF nnBox(r.X + 12.0f, nnY, r.Width - 24.0f, r.GetBottom() - nnY - 12.0f);
        if (nnBox.Height > 85.0f) {
            fillRoundRect(g, nnBox, 7.0f, Theme::rgb(0x070A10), &border);
            const auto& brain = ag.brain;
            const auto& inp = brain.activations[0];

            float gCell = std::min(7.5f, std::floor((nnBox.Height - 26.0f) / TetrisConst::ROWS));
            if (gCell < 3.0f) gCell = 3.0f;
            float gx = nnBox.X + 12.0f;
            float gy = nnBox.Y + (nnBox.Height - gCell * TetrisConst::ROWS) * 0.5f - 3.0f;
            Gdiplus::SolidBrush gBg(Theme::rgb(0x0E1622)), gLock(Theme::rgb(0xE2E8F0)), gAct(Theme::Accent());
            for (int rr = 0; rr < TetrisConst::ROWS; ++rr)
                for (int cc = 0; cc < TetrisConst::COLS; ++cc) {
                    float v = inp[rr * TetrisConst::COLS + cc];
                    g.FillRectangle(v > 0.5f ? &gLock : (v < -0.5f ? &gAct : &gBg), gx + cc * gCell, gy + rr * gCell, gCell - 0.6f, gCell - 0.6f);
                }
            drawStringR(g, L"INPUT", fSmall, Gdiplus::RectF(gx - 4, gy + gCell * TetrisConst::ROWS + 1, gCell * TetrisConst::COLS + 8, 12), Theme::Dim());

            size_t numDraw = brain.layerSizes.size() - 1;
            float startX = gx + gCell * TetrisConst::COLS + 36.0f;
            float endX = nnBox.GetRight() - 36.0f;
            std::vector<std::vector<Gdiplus::PointF>> pos(numDraw);
            for (size_t l = 1; l < brain.layerSizes.size(); ++l) {
                int n = brain.layerSizes[l];
                float t = (numDraw == 1) ? 0.5f : static_cast<float>(l - 1) / static_cast<float>(numDraw - 1);
                float lx = startX + t * (endX - startX);
                float step = (n > 1) ? std::min(26.0f, (nnBox.Height - 24.0f) / static_cast<float>(n - 1)) : 0.0f;
                float sy = nnBox.Y + (nnBox.Height - step * static_cast<float>(n - 1)) * 0.5f;
                pos[l - 1].resize(n);
                for (int i = 0; i < n; ++i) pos[l - 1][i] = Gdiplus::PointF(lx, sy + i * step);
            }

            // Peso más fuerte por neurona desde entrada 10x20 hacia capa oculta 1
            const auto& w0 = brain.weights[0];
            int inSz = brain.layerSizes[0];
            for (int o = 0; o < brain.layerSizes[1]; ++o) {
                int bestIn = 0;
                float bestAbs = 0.0f;
                const float* row = w0.data() + static_cast<size_t>(o) * inSz;
                for (int i = 0; i < 200 && i < inSz; ++i) {
                    float av = std::fabs(row[i]);
                    if (av > bestAbs) { bestAbs = av; bestIn = i; }
                }
                if (bestAbs > 0.14f) {
                    int rr = bestIn / TetrisConst::COLS, cc = bestIn % TetrisConst::COLS;
                    float wv = row[bestIn];
                    Gdiplus::Pen p(wv >= 0.0f ? Gdiplus::Color(48, 56, 189, 248) : Gdiplus::Color(48, 251, 113, 133), 0.85f);
                    g.DrawLine(&p, gx + cc * gCell + gCell * 0.5f, gy + rr * gCell + gCell * 0.5f, pos[0][o].X, pos[0][o].Y);
                }
            }

            for (size_t l = 1; l < brain.weights.size(); ++l) {
                const auto& w = brain.weights[l];
                const auto& prevAct = brain.activations[l];
                const auto& pPrev = pos[l - 1];
                const auto& pNext = pos[l];
                int prevN = static_cast<int>(pPrev.size()), nextN = static_cast<int>(pNext.size());
                for (int o = 0; o < nextN; ++o) {
                    const float* row = w.data() + static_cast<size_t>(o) * prevN;
                    for (int i = 0; i < prevN; ++i) {
                        float wv = row[i], st = std::fabs(wv);
                        if (st < 0.25f) continue;
                        int a = std::min(190, static_cast<int>(20 + std::fabs(prevAct[i]) * st * 145));
                        Gdiplus::Pen p(wv >= 0.0f ? Gdiplus::Color(static_cast<BYTE>(a), 56, 189, 248)
                                                  : Gdiplus::Color(static_cast<BYTE>(a), 251, 113, 133), 0.55f + st * 0.5f);
                        g.DrawLine(&p, pPrev[i], pNext[o]);
                    }
                }
            }

            for (size_t l = 0; l < numDraw; ++l) {
                bool isOut = (l == numDraw - 1);
                const auto& act = brain.activations[l + 1];
                float rad = isOut ? 6.6f : (pos[l].size() > 16 ? 3.5f : 4.6f);
                for (size_t i = 0; i < pos[l].size(); ++i) {
                    float v = act[i];
                    BYTE a = static_cast<BYTE>(48 + std::min(1.0f, std::fabs(v)) * 207);
                    Gdiplus::SolidBrush nb(v >= 0.0f ? Gdiplus::Color(a, 56, 189, 248) : Gdiplus::Color(a, 251, 113, 133));
                    g.FillEllipse(&nb, pos[l][i].X - rad, pos[l][i].Y - rad, rad * 2.0f, rad * 2.0f);
                    bool chosen = isOut && (static_cast<int>(i) == ag.lastAction);
                    Gdiplus::Pen np(chosen ? Theme::Gold() : Gdiplus::Color(70, 255, 255, 255), chosen ? 2.0f : 0.8f);
                    g.DrawEllipse(&np, pos[l][i].X - rad, pos[l][i].Y - rad, rad * 2.0f, rad * 2.0f);
                    if (isOut) drawStringL(g, TetrisConst::ACTION_SYMBOLS[i], fSmall, pos[l][i].X + 10.0f, pos[l][i].Y - 6.0f, chosen ? Theme::Gold() : Theme::Muted());
                }
            }
        }
    }

    void drawRecentLinesChart(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const std::wstring& title,
                              const std::vector<int>& recent, int currentLines,
                              const Gdiplus::Font& fH2, const Gdiplus::Font& fSub, const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, title, fH2, r.X + 12.0f, r.Y + 8.0f, Theme::Text());

        Gdiplus::RectF plot(r.X + 46.0f, r.Y + 34.0f, r.Width - 62.0f, r.Height - 54.0f);
        fillRoundRect(g, plot, 6.0f, Theme::rgb(0x080C12), &border);

        int count = static_cast<int>(recent.size()) + 1;
        int maxVal = std::max(5, currentLines);
        for (int v : recent) if (v > maxVal) maxVal = v;
        maxVal = static_cast<int>(std::ceil(maxVal * 1.15f));

        wchar_t buf[32];
        Gdiplus::Pen gridPen(Gdiplus::Color(16, 255, 255, 255), 1.0f);
        for (int i = 0; i <= 4; ++i) {
            float t = static_cast<float>(i) / 4.0f;
            float y = plot.Y + plot.Height * (1.0f - t);
            g.DrawLine(&gridPen, plot.X, y, plot.GetRight(), y);
            std::swprintf(buf, 32, L"%dL", static_cast<int>(maxVal * t));
            drawStringR(g, buf, fSmall, Gdiplus::RectF(r.X + 4, y - 7, 38, 14), Theme::Dim(), Gdiplus::StringAlignmentFar);
        }

        if (recent.empty()) {
            drawStringR(g, L"Partida en curso (barra verde crece en tiempo real con cada línea borrada)", fSub,
                        Gdiplus::RectF(plot.X + 44, plot.Y, plot.Width - 88, plot.Height), Theme::Muted());
        }

        float barW = std::min(36.0f, (plot.Width - 16.0f) / std::max(1, count));
        for (int i = 0; i < count; ++i) {
            bool isCur = (i == count - 1);
            int val = isCur ? currentLines : recent[i];
            float h = (static_cast<float>(val) / static_cast<float>(maxVal)) * (plot.Height - 4.0f);
            float bx = plot.X + 8.0f + i * barW;
            Gdiplus::SolidBrush br(isCur ? Theme::Green() : Theme::Accent());
            g.FillRectangle(&br, bx, plot.GetBottom() - h, std::max(3.0f, barW - 3.0f), std::max(2.0f, h));
        }
    }

    void drawEvolutionChart(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const EvolutionManager& evo,
                            const Gdiplus::Font& fH2, const Gdiplus::Font& fSub, const Gdiplus::Font& fSmall) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, L"Evolución por generación", fH2, r.X + 12.0f, r.Y + 8.0f, Theme::Text());
        Gdiplus::RectF plot(r.X + 46.0f, r.Y + 34.0f, r.Width - 88.0f, r.Height - 58.0f);
        fillRoundRect(g, plot, 6.0f, Theme::rgb(0x080C12), &border);

        const auto& hist = evo.history;
        if (hist.empty()) {
            drawStringR(g, L"Completa la generación 1 para ver la curva de aprendizaje", fSub, plot, Theme::Muted());
            return;
        }
        float maxFit = 100.0f;
        for (const auto& h : hist) maxFit = std::max(maxFit, h.bestFitness);
        maxFit *= 1.15f;

        std::vector<Gdiplus::PointF> bestPts, avgPts;
        for (size_t i = 0; i < hist.size(); ++i) {
            float x = (hist.size() == 1) ? plot.X + plot.Width * 0.5f
                      : plot.X + (static_cast<float>(i) / static_cast<float>(hist.size() - 1)) * plot.Width;
            bestPts.emplace_back(x, plot.Y + plot.Height * (1.0f - hist[i].bestFitness / maxFit));
            avgPts.emplace_back(x, plot.Y + plot.Height * (1.0f - hist[i].avgFitness / maxFit));
        }
        if (bestPts.size() >= 2) {
            Gdiplus::Pen pBest(Theme::Gold(), 2.0f), pAvg(Theme::Accent(), 1.6f);
            g.DrawLines(&pBest, bestPts.data(), static_cast<int>(bestPts.size()));
            g.DrawLines(&pAvg, avgPts.data(), static_cast<int>(avgPts.size()));
        }
        wchar_t buf[32];
        std::swprintf(buf, 32, L"%.0f", maxFit);
        drawStringR(g, buf, fSmall, Gdiplus::RectF(r.X + 4, plot.Y, 38, 14), Theme::Dim(), Gdiplus::StringAlignmentFar);
    }

    void drawDistributionBars(Gdiplus::Graphics& g, const Gdiplus::RectF& r,
                              const std::array<float, TetrisConst::ACT_COUNT>& dist,
                              const std::wstring& title, const std::wstring& sub,
                              const Gdiplus::Font& fH2, const Gdiplus::Font& fSub,
                              const Gdiplus::Font& fSmall, const Gdiplus::Font& fMono) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, title, fH2, r.X + 12.0f, r.Y + 8.0f, Theme::Text());
        drawStringL(g, sub, fSub, r.X + 12.0f, r.Y + 25.0f, Theme::Muted());

        static const uint32_t colors[5] = {0x38BDF8u, 0x60A5FAu, 0xC084FCu, 0x4ADE80u, 0x94A3B8u};
        static const wchar_t* labels[5] = {L"← Izq", L"→ Der", L"↻ Rotar", L"↓ Bajar", L"· Quieto"};
        wchar_t buf[32];
        for (int i = 0; i < 5; ++i) {
            float y = r.Y + 48.0f + i * 21.0f;
            drawStringL(g, labels[i], fSmall, r.X + 12.0f, y + 2.0f, Theme::Muted());
            float tx = r.X + 70.0f, tw = r.Width - 118.0f;
            Gdiplus::SolidBrush trk(Theme::rgb(0x182233)), fl(Theme::rgb(colors[i]));
            g.FillRectangle(&trk, tx, y + 4.0f, tw, 9.0f);
            g.FillRectangle(&fl, tx, y + 4.0f, tw * dist[i], 9.0f);
            std::swprintf(buf, 32, L"%d%%", static_cast<int>(dist[i] * 100.0f + 0.5f));
            drawStringR(g, buf, fMono, Gdiplus::RectF(r.GetRight() - 46.0f, y - 1.0f, 36.0f, 18.0f), Theme::Text(), Gdiplus::StringAlignmentFar);
        }
    }

    void drawHelpPanel(Gdiplus::Graphics& g, const Gdiplus::RectF& r, const EvolutionManager&,
                       const CrackLiveRunner&, const PolicyCnnLiveRunner&, const AppUiState& ui,
                       const Gdiplus::Font& fH2, const Gdiplus::Font& fSmall, const Gdiplus::Font& fSub) {
        auto border = Theme::Border();
        fillRoundRect(g, r, 10.0f, Theme::Panel(), &border);
        drawStringL(g, L"Atajos y estado", fH2, r.X + 12.0f, r.Y + 8.0f, Theme::Text());
        drawStringL(g, L"G: IA GM v2   C: IA Pro   S: Superviv.", fSmall, r.X + 12.0f, r.Y + 34.0f, Theme::Muted());
        drawStringL(g, L"P: Frame CNN   E: Evolución   H: Tú", fSmall, r.X + 12.0f, r.Y + 51.0f, Theme::Muted());
        drawStringL(g, L"1-4: Velocidad   Espacio: Pausa", fSmall, r.X + 12.0f, r.Y + 68.0f, Theme::Muted());
        drawStringL(g, L"R: Reiniciar partida o población", fSmall, r.X + 12.0f, r.Y + 85.0f, Theme::Muted());

        Gdiplus::RectF toastBox(r.X + 10.0f, r.GetBottom() - 42.0f, r.Width - 20.0f, 32.0f);
        fillRoundRect(g, toastBox, 5.0f, Theme::PanelAlt(), &border);
        drawStringR(g, ui.statusText, fSub, toastBox, Theme::Gold());
    }
};
