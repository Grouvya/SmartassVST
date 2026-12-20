#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

inline juce::PopupMenu makeActionSearchResults(const juce::PopupMenu& menu,
                                               const juce::String& search,
                                               int searchActionId)
{
    juce::PopupMenu results;
    results.addSectionHeader("Results for: " + search);
    int resultCount = 0;
    const auto collect = [&](const auto& self, const juce::PopupMenu& source,
                             const juce::String& path, bool parentEnabled) -> void {
        juce::PopupMenu::MenuItemIterator iterator(source);
        while (iterator.next())
        {
            const auto& item = iterator.getItem();
            if (item.subMenu != nullptr)
            {
                self(self, *item.subMenu, path.isEmpty() ? item.text : path + " / " + item.text,
                     parentEnabled && item.isEnabled);
                continue;
            }
            if (item.itemID == 0 || item.itemID == searchActionId || item.isSeparator || item.isSectionHeader)
                continue;
            const auto label = path.isEmpty() ? item.text : path + " / " + item.text;
            if (label.containsIgnoreCase(search))
            {
                auto copy = item;
                copy.text = label;
                copy.isEnabled = parentEnabled && item.isEnabled;
                results.addItem(std::move(copy));
                ++resultCount;
            }
        }
    };
    collect(collect, menu, {}, true);
    if (resultCount == 0)
        results.addItem(-1, "No matching actions", false);
    results.addSeparator();
    results.addItem(searchActionId, "Search Again... [Ctrl+F]");
    return results;
}
